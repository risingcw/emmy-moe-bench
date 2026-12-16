set(sample "${CMAKE_CURRENT_BINARY_DIR}/case.txt")
file(WRITE "${sample}" "2 2 2\n1 0\n0 1\n1 0\n")
execute_process(COMMAND "${SWEEP}" INPUT_FILE "${sample}"
    OUTPUT_VARIABLE rows RESULT_VARIABLE result)
if(NOT result EQUAL 0 OR NOT rows STREQUAL "1 0 1 1 2\n2 4 0 0 0\n")
    message(FATAL_ERROR "Unexpected sweep output: ${rows}")
endif()
file(WRITE "${sample}" "2 1 1\n0 0\n1\n")
execute_process(COMMAND "${SWEEP}" INPUT_FILE "${sample}"
    OUTPUT_VARIABLE rows RESULT_VARIABLE result ERROR_QUIET)
if(NOT result EQUAL 2 OR NOT rows STREQUAL "")
    message(FATAL_ERROR "An invalid permutation produced output")
endif()
file(REMOVE "${sample}")
