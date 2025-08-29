project(unitt_linsolver)

set(HEADER_DIR ${CMAKE_CURRENT_LIST_DIR})
file(GLOB_RECURSE SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
                            ${CMAKE_CURRENT_SOURCE_DIR}/*.cu)
file(GLOB HEADER_FILES ${HEADER_DIR}/*.h
                       ${HEADER_DIR}/*.cuh)

include_directories(SYSTEM ${HEADER_DIR} ${linsolvers_INCLUDE_DIRS})

add_executable(${PROJECT_NAME} ${SRC_FILES} ${HEADER_FILES})

target_link_libraries(${PROJECT_NAME} linsolvers)

add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})