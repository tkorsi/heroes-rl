# Opt-in live host; not linked into the ordinary client or Teacher runtime.
add_library(native_engine_session STATIC EngineSession.cpp EngineSession.h RuntimeEnvironment.cpp RuntimeEnvironment.h SessionHealth.h)
target_link_libraries(native_engine_session PUBLIC vcmi vcmiclientcommon vcmiservercommon)
target_include_directories(native_engine_session PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
add_executable(vcmisession SessionMain.cpp ResourceUsage.cpp ResourceUsage.h)
target_link_libraries(vcmisession PRIVATE native_engine_session)
add_dependencies(vcmisession ExplorerRL Nullkiller BattleAI)
vcmi_set_output_dir(vcmisession "")
enable_pch(native_engine_session)
enable_pch(vcmisession)
# Dedicated asset-free ownership admission fixture, built explicitly by tests.
add_executable(native_session_contract EXCLUDE_FROM_ALL tests/HostContract.cpp)
target_link_libraries(native_session_contract PRIVATE native_engine_session)
vcmi_set_output_dir(native_session_contract "")
# Dedicated, explicitly labelled real-engine lifecycle workload, never training.
add_executable(native_session_benchmark SessionBenchmark.cpp ResourceUsage.cpp)
target_link_libraries(native_session_benchmark PRIVATE native_engine_session)
add_dependencies(native_session_benchmark ExplorerRL Nullkiller BattleAI)
vcmi_set_output_dir(native_session_benchmark "")
enable_pch(native_session_benchmark)
# The ordinary client's own entry point as a library, for a game hosted in the process of its policy (HostEntry.cpp).
# Nothing else links it; vcmiclient is built from the same source as before.
add_library(vcmiclienthost SHARED HostEntry.cpp ${CMAKE_SOURCE_DIR}/clientapp/EntryPoint.cpp)
set_source_files_properties(${CMAKE_SOURCE_DIR}/clientapp/EntryPoint.cpp PROPERTIES
	COMPILE_DEFINITIONS "main=heroes_vcmi_client_main" SKIP_PRECOMPILE_HEADERS ON)
set_source_files_properties(HostEntry.cpp PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
target_include_directories(vcmiclienthost PRIVATE ${CMAKE_SOURCE_DIR}/clientapp)
target_link_libraries(vcmiclienthost PRIVATE vcmiclientcommon)
add_dependencies(vcmiclienthost ExplorerRL Nullkiller BattleAI)
vcmi_set_output_dir(vcmiclienthost "")
