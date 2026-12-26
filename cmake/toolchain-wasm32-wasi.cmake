set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR wasm32)

find_program(LYE_WASM_CC NAMES clang-18 clang)
find_program(LYE_WASM_CXX NAMES clang++-18 clang++)
find_program(LYE_WASM_AR NAMES llvm-ar-18 llvm-ar)
find_program(LYE_WASM_RANLIB NAMES llvm-ranlib-18 llvm-ranlib)
if(NOT LYE_WASM_CC OR NOT LYE_WASM_CXX)
  message(FATAL_ERROR
    "Could not find clang/clang++ compiler for wasm32-wasi target.")
endif()

set(CMAKE_C_COMPILER ${LYE_WASM_CC})
set(CMAKE_CXX_COMPILER ${LYE_WASM_CXX})
set(CMAKE_C_COMPILER_TARGET wasm32-wasi)
set(CMAKE_CXX_COMPILER_TARGET wasm32-wasi)
if(LYE_WASM_AR)
  set(CMAKE_AR ${LYE_WASM_AR})
endif()
if(LYE_WASM_RANLIB)
  set(CMAKE_RANLIB ${LYE_WASM_RANLIB})
endif()

set(CMAKE_C_FLAGS_INIT "-msimd128")
set(CMAKE_CXX_FLAGS_INIT "-msimd128 -fno-exceptions")
set(CMAKE_EXECUTABLE_SUFFIX_C ".wasm")
set(CMAKE_EXECUTABLE_SUFFIX_CXX ".wasm")

# WASI targets static executables without ELF dynamic shared objects.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LYE_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(LYE_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)

set(CMAKE_FIND_ROOT_PATH /usr/include/wasm32-wasi /usr/lib/wasm32-wasi)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
