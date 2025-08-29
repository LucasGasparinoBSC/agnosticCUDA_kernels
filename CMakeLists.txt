# Set minimum CMake version
cmake_minimum_required(VERSION 3.15)

# Set project name, version and languages
project(agnosticFunction LANGUAGES C CXX CUDA)

# Options
option(UNIT_TESTING "Enable unit tests" ON)
option(USE_GPU "Enable GPU support" ON)

# Folder with files configuring extra CMake options
set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# Set library types to be shared
set(LIBRARY_TYPE SHARED)

# Set a default build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Set compilation config for certain compilers
message(STATUS "CXX compiler: ${CMAKE_CXX_COMPILER_ID}")
## GNU compilers
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
	set(CMAKE_C_FLAGS "-cpp -llapacke -llapack -lblas -lm")
	set(CMAKE_C_FLAGS_DEBUG "-g -Wall -Wextra -Wsign-conversion -Wold-style-cast")
	set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native")
    set(CMAKE_CXX_FLAGS "-cpp -llapacke -llapack -lblas -lm")
    set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -Wall -Wextra -Wsign-conversion -Wold-style-cast")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3")
## Intel LLVM
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set(CMAKE_C_FLAGS "-qmkl")
    set(CMAKE_C_FLAGS_DEBUG "-g -Wall -Wextra -Wsign-conversion -Wold-style-cast")
    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native")
    set(CMAKE_CXX_FLAGS "-qmkl")
    set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -Wall -Wextra -Wsign-conversion -Wold-style-cast")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3")
## NVHPC compilers
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC" OR CMAKE_CXX_COMPILER_ID STREQUAL "PGI")
	set(CMAKE_C_FLAGS "-cpp -lstdc++ -gpu=cc61,lineinfo -acc -cuda -Minfo=accel -llapacke -llapack -lblas -lm")
	set(CMAKE_C_FLAGS_DEBUG "-g -Minform=inform -C -Mbounds -Mchkstk -traceback -Ktrap=fp,unf")
	set(CMAKE_C_FLAGS_RELEASE "-fast -O3")
    set(CMAKE_CXX_FLAGS "-cpp -lstdc++ -gpu=cc61,lineinfo -acc -cuda -Minfo=accel -llapacke -llapack -lblas -lm")
    set(CMAKE_CXX_FLAGS_DEBUG "-g -Minform=inform -C -Mbounds -Mchkstk -traceback -Ktrap=fp,unf")
    set(CMAKE_CXX_FLAGS_RELEASE "-fast -O3")
endif()

# NVCC compiler flags
if (USE_GPU)
    set(CMAKE_CUDA_ARCHITECTURES "61")
    set(CMAKE_CUDA_FLAGS "-arch=sm_61 -res-usage --extended-lambda")
    set(CMAKE_CUDA_FLAGS_DEBUG "-O0 -g -G")
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -lineinfo")
endif()

# Set C/C++ standard
set(CMAKE_CXX_STANDARD 17)

# use, i.e. don't skip the full RPATH for the build tree
set(CMAKE_SKIP_BUILD_RPATH FALSE)

# when building, don't use the install RPATH already
# (but later on when installing)
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)

set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")

# add the automatically determined parts of the RPATH
# which point to directories outside the build tree to the install RPATH
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# the RPATH to be used when installing, but only if it's not a system directory
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_PREFIX}/lib" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
endif("${isSystemDir}" STREQUAL "-1")

add_subdirectory(src)

# Enable testing
if(UNIT_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()