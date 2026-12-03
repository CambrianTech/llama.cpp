// Continuum fork (CONTINUUM-ENGINE 4.16, "restore is the norm"): a persona's saved blocks on disk and back, so a restart
// demotes her instead of dropping her. The file holds what a move already copies (her K/V rows per layer, her occupied
// cells, her recurrent rows) plus who she is and the memory layout they were taken from. Nothing is re-serialized or
// recomputed: rows are written and read as bytes.
//
// A write goes to `<path>.tmp` and is renamed into place, so a crash mid-write never leaves a torn file that reads as
// hers; the rename replaces an existing file on every platform (POSIX rename, Windows MoveFileEx). A read checks every
// layer length against the geometry her preparation recorded before it allocates, fills temporaries, and commits them to
// her blocks only when every check passed (owner, epoch, both layout
// fingerprints, layer and cell counts, a complete read), so a refused read leaves her as she was.

#include "llama.h"
#include "llama-persona.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#include <string>
#include <vector>

namespace {

// A spawned GPU monitor must never keep a record open after the owner closes it for rename.
#ifdef _WIN32
constexpr const char * record_write_mode = "wbN";
constexpr const char * record_read_mode  = "rbN";
#else
constexpr const char * record_write_mode = "wb";
constexpr const char * record_read_mode  = "rb";
#endif
constexpr uint32_t MAGIC   = 0x31425043; // "CPB1"
// 2: the stop's generation, and where her attention rows are (in her attached storage, or in this record).
// 1 is read as a record holding her rows with no generation: the one migration of minds a format-1 stop preserved.
constexpr uint32_t VERSION = 3; // recurrent layout describes one saved cell
constexpr uint8_t ROWS_IN_RECORD  = 0;
constexpr uint8_t ROWS_IN_STORAGE = 1;
// one occupied cell on disk: index (u32), position, 2D extension x and y (i32 each), whether her sequence holds it (u8)
constexpr size_t CELL_BYTES = 4 + 4 + 4 + 4 + 1;

struct writer {
    std::FILE * f;
    bool ok = true;
    int  os_error = 0; // the OS's error at the first short write
    // `n` bytes at `p` in one write, once nothing before failed
    void out(const void * p, size_t n) {
        if (ok && n > 0 && std::fwrite(p, 1, n, f) != n) {
            ok = false;
            os_error = errno;
        }
    }
    template <typename T> void put(const T & v) { out(&v, sizeof(T)); }
    // bytes already laid out, in one write
    void raw(const std::vector<uint8_t> & b) { out(b.data(), b.size()); }
    template <typename R> void bytes(const R & b) {
        put<uint64_t>(b.size());
        out(b.data(), b.size());
    }
    // her rows straight from her own storage (the Core's pointer move): each layer one device-to-host transfer of
    // exactly her rows into one reused buffer, then one write. The same format as rows(), so either reader takes it.
    // The buffer is the device's pinned host memory where it has one (CUDA): the DMA lands where the write reads, with
    // no driver bounce copy through pageable memory. A device without one (CPU, Metal's shared memory) has no faster
    // host memory to offer, so the buffer is ordinary memory.
    void rows_of(const std::vector<ggml_tensor *> & layers, const std::vector<size_t> & row, uint32_t n_rows) {
        put<uint32_t>((uint32_t) layers.size());
        size_t largest = 0;
        ggml_backend_buffer_type_t pinned = nullptr;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i] != nullptr) {
                largest = std::max(largest, row[i] * n_rows);
                const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layers[i]->buffer));
                pinned = pinned ? pinned : (dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr);
            }
        }
        ggml_backend_buffer_ptr held(pinned && largest > 0 ? ggml_backend_buft_alloc_buffer(pinned, largest) : nullptr);
        std::vector<uint8_t> ordinary(held ? 0 : largest);
        uint8_t * staging = held ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(held.get())) : ordinary.data();
        for (size_t i = 0; i < layers.size() && ok; ++i) {
            const size_t n = layers[i] ? row[i] * n_rows : 0;
            put<uint64_t>(n);
            if (n > 0) {
                ggml_backend_tensor_get(layers[i], staging, 0, n);
                out(staging, n);
            }
        }
    }
    template <typename R> void rows(const std::vector<R> & layers) {
        put<uint32_t>((uint32_t) layers.size());
        for (const auto & layer : layers) {
            bytes(layer);
        }
    }
};

struct reader {
    std::FILE * f;
    bool ok = true;
    // the OS's error behind a short read; 0 when the file simply ended (a truncated file)
    int os_error() const { return std::ferror(f) ? errno : 0; }
    template <typename T> T get() {
        T v{};
        ok = ok && std::fread(&v, sizeof(T), 1, f) == 1;
        return v;
    }
    // exactly `n` bytes in one read (`n` from this memory's own bounds, never a length the file claims)
    bool raw(std::vector<uint8_t> & out, size_t n) {
        out.resize(n);
        ok = ok && (n == 0 || std::fread(out.data(), 1, n, f) == n);
        return ok;
    }
    // one layer's bytes, refused unless the file says exactly `expect` (from this memory's geometry): no buffer is ever
    // sized from a length the file claims, so a truncated or foreign file allocates nothing (Codex on #155)
    template <typename R> bool bytes(R & out, size_t expect) {
        const uint64_t n = get<uint64_t>();
        if (!ok || n != expect) {
            return false;
        }
        out.resize(n);
        ok = n == 0 || std::fread(out.data(), 1, n, f) == n;
        return ok;
    }
    // every layer, each the length `expect` names; a file with another layer count is not this memory's
    template <typename R> bool rows(std::vector<R> & out, const std::vector<size_t> & expect) {
        const uint32_t n = get<uint32_t>();
        if (!ok || n != expect.size()) {
            return false;
        }
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!bytes(out[i], expect[i])) {
                return false;
            }
        }
        return ok;
    }
};

// Replace `path` with the finished `tmp` in one step. POSIX rename replaces an existing destination; the Windows CRT's
// refuses one (Codex on #155, UCRT on BigMama: -1 with the old body intact), so a second save to her fixed path failed.
// Returns the OS's error, 0 on success.
int32_t replace_file(const std::string & tmp, const char * path) {
#ifdef _WIN32
    return MoveFileExA(tmp.c_str(), path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0 ? 0 : (int32_t) GetLastError();
#else
    return std::rename(tmp.c_str(), path) == 0 ? 0 : errno;
#endif
}

// Her file call failed at `step` with the OS's `os_error`: kept for llama_persona_last_io_failure, returned as io_error.
int32_t io_failed(const llama_persona_blocks & b, llama_persona_io_step step, int32_t os_error) {
    b.io_failed = { step, os_error };
    return (int32_t) llama_persona_move::io_error;
}

// A finished write: flushed, closed and moved over `path`, or the step that failed (its tmp removed).
int32_t finish_write(const llama_persona_blocks & b, writer & w, const std::string & tmp, const char * path) {
    llama_persona_io_receipt failed { LLAMA_PERSONA_IO_NONE, 0 };
    if (!w.ok) {
        failed = { LLAMA_PERSONA_IO_WRITE, w.os_error };
    } else if (std::fflush(w.f) != 0) {
        failed = { LLAMA_PERSONA_IO_FLUSH, errno };
    }
    const bool closed = std::fclose(w.f) == 0;
    if (failed.step == LLAMA_PERSONA_IO_NONE && !closed) {
        failed = { LLAMA_PERSONA_IO_CLOSE, errno };
    }
    if (failed.step == LLAMA_PERSONA_IO_NONE) {
        if (const int32_t os = replace_file(tmp, path); os != 0) {
            failed = { LLAMA_PERSONA_IO_REPLACE, os };
        }
    }
    if (failed.step != LLAMA_PERSONA_IO_NONE) {
        std::remove(tmp.c_str());
        return io_failed(b, (llama_persona_io_step) failed.step, failed.os_error);
    }
    return (int32_t) llama_persona_move::done;
}

// her recurrent storage's r (`which` 0) or s (1) tensor of every layer, from its layer-major r, s, p list
std::vector<ggml_tensor *> recurrent(const llama_rs_storage & storage, size_t which) {
    std::vector<ggml_tensor *> out;
    for (size_t i = which; i < storage.own.t.size(); i += 3) {
        out.push_back(storage.own.t[i]);
    }
    return out;
}

struct closes {
    std::FILE * f;
    ~closes() { if (f) { std::fclose(f); } }
};

} // namespace

int32_t llama_persona_write_file(const llama_persona * persona, const char * path, uint64_t generation) {
    const auto & b = persona->blocks;
    b.pending.settle(); // her rows are read below: her queued copies land first
    if (!b.owned) {
        return (int32_t) llama_persona_move::file_mismatch; // never saved: these blocks hold nothing of hers to write
    }
    const std::string tmp = std::string(path) + ".tmp";
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    std::FILE * f = std::fopen(tmp.c_str(), record_write_mode);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, errno);
    }
    writer w { f };
    w.put(MAGIC);
    w.put(VERSION);
    w.put<uint64_t>(b.owner);
    w.put<uint64_t>(b.owner_epoch);
    w.put<int32_t>(b.seq);
    w.put<uint64_t>(b.kv_rows); // not the stream size: a restart's window may differ
    w.put<uint64_t>(b.rs_rows);
    w.put<uint64_t>(generation);
    // attention: where her rows are, then her occupied cells (position, 2D extension, whether her sequence holds it).
    // In attached storage they are already in the caller's file: the record names its bytes and carries none of them.
    const size_t attached = b.kv.storage.attached_bytes;
    w.put<uint8_t>(attached > 0 ? ROWS_IN_STORAGE : ROWS_IN_RECORD);
    w.put<uint64_t>(attached);
    w.put<uint32_t>(b.kv.n_rows);
    if (attached > 0) {
        // nothing: her rows are her storage
    } else if (b.kv.storage.held()) {
        w.rows_of(b.kv.storage.k, b.geometry.k_row, b.kv.n_rows);
        w.rows_of(b.kv.storage.v, b.geometry.v_row, b.kv.n_rows);
    } else {
        w.rows(b.kv.k);
        w.rows(b.kv.v);
    }
    const uint32_t n_cells = b.kv.cells.size();
    w.put<uint32_t>(n_cells);
    uint32_t occupied = 0;
    for (uint32_t i = 0; i < n_cells; ++i) {
        occupied += b.kv.cells.is_empty(i) ? 0 : 1;
    }
    w.put<uint32_t>(occupied);
    // her occupied cells as one packed table (index, position, 2D extension, whether her sequence holds it), written in
    // one transfer: at 30k cells a write per field cost milliseconds of a stop
    std::vector<uint8_t> table(size_t(occupied) * CELL_BYTES);
    uint8_t * at = table.data();
    for (uint32_t i = 0; i < n_cells; ++i) {
        if (b.kv.cells.is_empty(i)) {
            continue;
        }
        const auto & ext = b.kv.cells.ext_get(i);
        const llama_pos pos = b.kv.cells.pos_get(i);
        const uint8_t hers = b.seq >= 0 && b.kv.cells.seq_has(i, b.seq) ? 1 : 0;
        std::memcpy(at, &i, 4);
        std::memcpy(at + 4, &pos, 4);
        std::memcpy(at + 8, &ext.x, 4);
        std::memcpy(at + 12, &ext.y, 4);
        at[16] = hers;
        at += CELL_BYTES;
    }
    w.raw(table);
    // recurrent: her cell's record, then her rows in every snapshot group unless they are in her attached storage
    w.put<uint8_t>(b.rs.has_state ? 1 : 0);
    w.put<llama_pos>(b.rs.pos);
    w.put<uint32_t>(b.rs.rs_idx);
    if (attached > 0 && b.rs.storage.held()) {
        // nothing: her recurrent rows are her storage too (slice 2c)
    } else if (b.rs.storage.held()) {
        const uint32_t whole = b.rs.has_state ? 1 : 0; // her storage tensor is her rows in every group: whole or none
        w.rows_of(recurrent(b.rs.storage, 0), b.geometry.r_bytes, whole);
        w.rows_of(recurrent(b.rs.storage, 1), b.geometry.s_bytes, whole);
    } else {
        w.rows(b.rs.r);
        w.rows(b.rs.s);
    }
    return finish_write(b, w, tmp, path);
}

int32_t llama_persona_read_file(llama_persona * persona, const char * path, uint64_t generation) {
    auto & b = persona->blocks;
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    std::FILE * f = std::fopen(path, record_read_mode);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, errno);
    }
    closes guard { f };
    reader r { f };
    const auto mismatch = (int32_t) llama_persona_move::file_mismatch;
    const uint32_t magic = r.get<uint32_t>();
    const uint32_t version = r.get<uint32_t>();
    if (!r.ok || magic != MAGIC || version < 1 || version > VERSION) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    const uint64_t owner = r.get<uint64_t>();
    const uint64_t epoch = r.get<uint64_t>();
    const int32_t  seq   = r.get<int32_t>();
    if (!r.ok) {
        return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // hers only: the persona and epoch her token history names (the identity every move checks)
    if (owner != persona->tokens->persona() || epoch != persona->tokens->epoch()) {
        return mismatch;
    }
    // this memory's rows only: the row format (layers, types, widths) and the recurrent layout her prepared blocks carry;
    // the stream size may differ, and she fits when her rows and every cell she occupies are inside this stream
    if (r.get<uint64_t>() != b.kv_rows || !b.accepts_recorded_rs(r.get<uint64_t>(), version < 3) || !r.ok) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // format 2: this stop's record only, and where her rows are. A record whose rows are in storage binds only to attached
    // storage of exactly the bytes it names (her own file, mapped by the caller); one whose rows are here fills any storage.
    uint8_t rows_in = ROWS_IN_RECORD;
    if (version >= 2) {
        const uint64_t written_in = r.get<uint64_t>();
        rows_in = r.get<uint8_t>();
        const uint64_t storage_bytes = r.get<uint64_t>();
        if (!r.ok) {
            return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
        }
        if (written_in != generation || rows_in > ROWS_IN_STORAGE) {
            return mismatch;
        }
        if (rows_in == ROWS_IN_STORAGE && (storage_bytes == 0 || storage_bytes != b.kv.storage.attached_bytes)) {
            return mismatch;
        }
    }
    const uint32_t stream_cells = b.kv.cells.size();
    const uint32_t n_rows = r.get<uint32_t>();
    if (r.ok && n_rows > stream_cells) {
        return mismatch; // she holds more than this stream: it never fits her
    }
    // every length the file may hold, from this memory's geometry (persona_prepare), before anything is read into memory
    const auto & g = b.geometry;
    std::vector<size_t> k_bytes(g.k_row.size()), v_bytes(g.v_row.size());
    for (size_t i = 0; i < g.k_row.size(); ++i) {
        k_bytes[i] = g.k_row[i] * n_rows;
    }
    for (size_t i = 0; i < g.v_row.size(); ++i) {
        v_bytes[i] = g.v_row[i] * n_rows;
    }
    std::vector<llama_persona_rows> k, v, rs_r, rs_s;
    const bool rows_here = rows_in == ROWS_IN_RECORD;
    if (!r.ok || (rows_here && (!r.rows(k, k_bytes) || !r.rows(v, v_bytes)))) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    const uint32_t n_cells = r.get<uint32_t>();
    const uint32_t occupied = r.get<uint32_t>();
    if (!r.ok || occupied > n_cells || occupied > stream_cells) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    struct cell { uint32_t i; llama_pos pos; llama_kv_cell_ext ext; bool hers; };
    // her cell table in one transfer, sized from `occupied` only once it is known to fit this stream (checked above)
    std::vector<uint8_t> table;
    if (!r.raw(table, size_t(occupied) * CELL_BYTES)) {
        return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    std::vector<cell> cells(occupied);
    const uint8_t * at = table.data();
    for (auto & c : cells) {
        std::memcpy(&c.i, at, 4);
        std::memcpy(&c.pos, at + 4, 4);
        std::memcpy(&c.ext.x, at + 8, 4);
        std::memcpy(&c.ext.y, at + 12, 4);
        c.hers = at[16] != 0;
        at += CELL_BYTES;
        if (c.i >= stream_cells) {
            return mismatch;
        }
    }
    const bool has_state = r.get<uint8_t>() != 0;
    const llama_pos rs_pos = r.get<llama_pos>();
    const uint32_t rs_idx = r.get<uint32_t>();
    // her recurrent rows are whole when she held state and absent when she did not (persona_check_save)
    const std::vector<size_t> r_bytes = has_state ? g.r_bytes : std::vector<size_t>(g.r_bytes.size(), 0);
    const std::vector<size_t> s_bytes = has_state ? g.s_bytes : std::vector<size_t>(g.s_bytes.size(), 0);
    // her recurrent rows are here unless her record says her rows are in storage and she holds recurrent storage
    const bool rs_here = rows_here || !b.rs.storage.held();
    if (!r.ok || (rs_here && (!r.rows(rs_r, r_bytes) || !r.rows(rs_s, s_bytes)))) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // every check passed: commit. Her cells start from the empty, stream-sized object her preparation made.
    llama_kv_cells restored;
    restored.resize(stream_cells);
    for (const auto & c : cells) {
        restored.pos_set(c.i, c.pos);
        restored.ext_set(c.i, c.ext);
        if (c.hers) {
            restored.seq_add(c.i, seq);
        }
    }
    b.pending.settle(); // her rows are replaced below: none of her old ones may still be in flight
    b.kv.n_rows = n_rows;
    b.kv.rows_id = 0;   // written by the CPU: no stream holds these rows
    if (b.kv.storage.held()) {
        // the Core's pointer move: her rows land in her own storage, one transfer per layer
        for (size_t i = 0; i < k.size(); ++i) {
            if (!k[i].empty()) { ggml_backend_tensor_set(b.kv.storage.k[i], k[i].data(), 0, k[i].size()); }
            if (!v[i].empty()) { ggml_backend_tensor_set(b.kv.storage.v[i], v[i].data(), 0, v[i].size()); }
        }
    } else {
        b.kv.k.swap(k);
        b.kv.v.swap(v);
    }
    b.kv.cells.swap(restored);
    b.rs.has_state = has_state;
    b.rs.pos = rs_pos;
    b.rs.rs_idx = rs_idx;
    if (b.rs.storage.held()) {
        // her recurrent rows land in her own storage, one transfer per tensor (none when they are already there)
        const std::vector<ggml_tensor *> rs_r_to = recurrent(b.rs.storage, 0), rs_s_to = recurrent(b.rs.storage, 1);
        for (size_t i = 0; i < rs_r.size() && i < rs_r_to.size(); ++i) {
            if (!rs_r[i].empty()) { ggml_backend_tensor_set(rs_r_to[i], rs_r[i].data(), 0, rs_r[i].size()); }
            if (!rs_s[i].empty()) { ggml_backend_tensor_set(rs_s_to[i], rs_s[i].data(), 0, rs_s[i].size()); }
        }
    } else {
        b.rs.r.swap(rs_r);
        b.rs.s.swap(rs_s);
    }
    b.seq = seq;
    b.owned = true;
    b.owner = owner;
    b.owner_epoch = epoch;
    return (int32_t) llama_persona_move::done;
}

// Her checkpoint across a restart (CONTINUUM-ENGINE 4.15 and 4.16): the recurrent rows a checkpoint holds and where she
// was, beside her record of the same stop. Without it a hybrid mind restored with every token she held could not rewind
// to her view's end, so the first turn after a restart re-prefilled her whole prompt (the M5, 2026-11-27: Aiko shared
// 214,911 of 246,764 tokens with what she held and prefilled 1,019 s). Its validity before the stop is a receipt in her
// cells (lineage and an uncut mark); a restart gives her new cells, so the read stamps it with theirs: a checkpoint is
// written only while that receipt holds against the blocks it is written with, and read only into blocks restored
// from the record of the same generation, holding its position.
namespace {

constexpr uint32_t CHECKPOINT_MAGIC   = 0x314B5043; // "CPK1"
constexpr uint32_t CHECKPOINT_VERSION = 2; // same one-cell geometry as its record

} // namespace

static int32_t checkpoint_write_file(const llama_persona * persona, const llama_persona_checkpoint * checkpoint, const char * path, uint64_t generation) {
    const auto & b = persona->blocks;
    const auto & c = checkpoint->blocks;
    if (!c.taken) {
        return (int32_t) llama_persona_move::no_checkpoint;
    }
    if (!b.owned || c.owner.persona != b.owner || c.owner.epoch != b.owner_epoch) {
        return (int32_t) llama_persona_move::wrong_owner;
    }
    if (c.rs_layout != b.rs_layout) {
        return (int32_t) llama_persona_move::layout_mismatch;
    }
    // still hers as taken: the cells it was taken from, uncut at or below its position since, holding it
    if (b.kv.cells.lineage() != c.lineage || !b.kv.cells.holds_checkpoint(c.mark)) {
        return (int32_t) llama_persona_move::checkpoint_stale;
    }
    if (b.seq < 0 || c.pos > b.kv.cells.seq_pos_max(b.seq)) {
        return (int32_t) llama_persona_move::checkpoint_ahead;
    }
    const std::string tmp = std::string(path) + ".tmp";
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    std::FILE * f = std::fopen(tmp.c_str(), record_write_mode);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, errno);
    }
    writer w { f };
    w.put(CHECKPOINT_MAGIC);
    w.put(CHECKPOINT_VERSION);
    w.put<uint64_t>(b.owner);
    w.put<uint64_t>(b.owner_epoch);
    w.put<uint64_t>(b.rs_rows);
    w.put<uint64_t>(generation);
    w.put<llama_pos>(c.pos);
    w.put<uint8_t>(c.rs.has_state ? 1 : 0);
    w.put<llama_pos>(c.rs.pos);
    w.put<uint32_t>(c.rs.rs_idx);
    w.rows(c.rs.r);
    w.rows(c.rs.s);
    return finish_write(b, w, tmp, path);
}

static int32_t checkpoint_read_file(llama_persona * persona, const char * path, uint64_t generation, llama_persona_checkpoint * out) {
    auto & b = persona->blocks;
    auto & c = out->blocks;
    c.taken = false; // a refused read leaves nothing taken, never a stale checkpoint
    if (!b.owned) {
        return (int32_t) llama_persona_move::file_mismatch; // her record was not read back: nothing to bind it to
    }
    b.io_failed = { LLAMA_PERSONA_IO_NONE, 0 };
    std::FILE * f = std::fopen(path, record_read_mode);
    if (f == nullptr) {
        return io_failed(b, LLAMA_PERSONA_IO_OPEN, errno);
    }
    closes guard { f };
    reader r { f };
    const auto mismatch = (int32_t) llama_persona_move::file_mismatch;
    const uint32_t magic   = r.get<uint32_t>();
    const uint32_t version = r.get<uint32_t>();
    const uint64_t owner   = r.get<uint64_t>();
    const uint64_t epoch   = r.get<uint64_t>();
    const uint64_t layout  = r.get<uint64_t>();
    const uint64_t written = r.get<uint64_t>();
    const llama_pos pos    = r.get<llama_pos>();
    const bool has_state   = r.get<uint8_t>() != 0;
    const llama_pos rs_pos = r.get<llama_pos>();
    const uint32_t rs_idx  = r.get<uint32_t>();
    if (!r.ok) {
        return io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // hers, of this stop, for this memory, at a position her restored cells hold
    if (magic != CHECKPOINT_MAGIC || version < 1 || version > CHECKPOINT_VERSION || owner != b.owner || epoch != b.owner_epoch ||
        !b.accepts_recorded_rs(layout, version == 1) || written != generation || pos < 0 || b.seq < 0 || pos > b.kv.cells.seq_pos_max(b.seq)) {
        return mismatch;
    }
    // every row length from this memory's geometry (persona_prepare), never one the file claims
    const auto & g = b.geometry;
    const std::vector<size_t> r_bytes = has_state ? g.r_bytes : std::vector<size_t>(g.r_bytes.size(), 0);
    const std::vector<size_t> s_bytes = has_state ? g.s_bytes : std::vector<size_t>(g.s_bytes.size(), 0);
    std::vector<llama_persona_rows> rs_r, rs_s;
    if (!r.rows(rs_r, r_bytes) || !r.rows(rs_s, s_bytes)) {
        return r.ok ? mismatch : io_failed(b, LLAMA_PERSONA_IO_READ, r.os_error());
    }
    // every check passed: bind it to her restored cells, as a take would have. Both allocations come first (a refusal
    // here leaves her cells and the checkpoint as they were); what follows reserves nothing and cannot throw.
    llama_kv_cells::checkpoint_position mark = std::make_shared<const llama_pos>(pos);
    b.kv.cells.prepare_checkpoint();
    b.kv.cells.mark_checkpoint(mark);
    c.seq          = b.seq;
    c.pos          = pos;
    c.owner        = llama_persona_identity { owner, epoch };
    c.lineage      = b.kv.cells.lineage();
    c.mark         = std::move(mark);
    c.rs_layout    = b.rs_layout;
    c.rs.has_state = has_state;
    c.rs.pos       = rs_pos;
    c.rs.rs_idx    = rs_idx;
    c.rs.r.swap(rs_r);
    c.rs.s.swap(rs_s);
    c.taken = true;
    return (int32_t) llama_persona_move::done;
}

// The exported boundary of both (Codex on #164): every allocation inside them (the path's staging name, row lengths from
// the geometry, the rows read, the receipt) may throw std::bad_alloc under memory pressure, and nothing may cross the C
// ABI into the caller. A refused write leaves no file of hers changed (the staging file is the only one opened, and only
// after its name is allocated); a refused read leaves nothing taken and her cells as they were (its commit allocates first).
int32_t llama_persona_checkpoint_write_file(const llama_persona * persona, const llama_persona_checkpoint * checkpoint, const char * path, uint64_t generation) {
    try {
        return checkpoint_write_file(persona, checkpoint, path, generation);
    } catch (const std::bad_alloc &) {
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

int32_t llama_persona_checkpoint_read_file(llama_persona * persona, const char * path, uint64_t generation, llama_persona_checkpoint * out) {
    try {
        return checkpoint_read_file(persona, path, generation, out);
    } catch (const std::bad_alloc &) {
        out->blocks.taken = false;
        return (int32_t) llama_persona_move::out_of_memory;
    }
}

llama_persona_io_receipt llama_persona_last_io_failure(const llama_persona * persona) {
    return persona->blocks.io_failed;
}
