set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

find_program(LYE_RISCV64_CC NAMES riscv64-linux-gnu-gcc-14 riscv64-linux-gnu-gcc)
find_program(LYE_RISCV64_CXX NAMES riscv64-linux-gnu-g++-14 riscv64-linux-gnu-g++)
if(NOT LYE_RISCV64_CC OR NOT LYE_RISCV64_CXX)
  message(FATAL_ERROR
    "Could not find riscv64-linux-gnu GCC/G++ cross-compiler.")
endif()

set(CMAKE_C_COMPILER ${LYE_RISCV64_CC})
set(CMAKE_CXX_COMPILER ${LYE_RISCV64_CXX})

set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
