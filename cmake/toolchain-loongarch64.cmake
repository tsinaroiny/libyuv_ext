set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR loongarch64)

find_program(LYE_LA64_CC NAMES loongarch64-linux-gnu-gcc-14 loongarch64-linux-gnu-gcc)
find_program(LYE_LA64_CXX NAMES loongarch64-linux-gnu-g++-14 loongarch64-linux-gnu-g++)
if(NOT LYE_LA64_CC OR NOT LYE_LA64_CXX)
  message(FATAL_ERROR
    "Could not find loongarch64-linux-gnu GCC/G++ cross-compiler.")
endif()

set(CMAKE_C_COMPILER ${LYE_LA64_CC})
set(CMAKE_CXX_COMPILER ${LYE_LA64_CXX})

set(CMAKE_FIND_ROOT_PATH /usr/loongarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
