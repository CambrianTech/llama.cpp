# Continuum fork: the paging subsystem (THE-FORK-ON-SAGE.md lane 1), one adapter per host.
target_sources(llama PRIVATE paging/region.cpp paging/virtual_cells.cpp $<IF:$<BOOL:${WIN32}>,paging/host_windows.cpp,paging/host_posix.cpp>)
