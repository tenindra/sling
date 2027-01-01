# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT
#
# Runs a test command and asserts both its exact exit status and a regex over
# its combined output. CTest's PASS_REGULAR_EXPRESSION ignores exit status, so
# this wrapper keeps exit codes (0 success, 1 data error, 2 usage error) tested.
#
# Invoked as:
#   cmake -DEXPECTED_RC=<int> -DREGEX=<pattern> -P run_check.cmake -- CMD [ARGS...]

set(cmd)
set(after_sep FALSE)
math(EXPR last "${CMAKE_ARGC} - 1")
foreach(i RANGE 0 ${last})
  set(arg "${CMAKE_ARGV${i}}")
  if(after_sep)
    list(APPEND cmd "${arg}")
  elseif(arg STREQUAL "--")
    set(after_sep TRUE)
  endif()
endforeach()

if(NOT cmd)
  message(FATAL_ERROR "run_check.cmake: missing command after --")
endif()

execute_process(
  COMMAND ${cmd}
  RESULT_VARIABLE rc
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err
)
set(combined "${out}${err}")

if(NOT "${rc}" STREQUAL "${EXPECTED_RC}")
  message(FATAL_ERROR
    "expected exit status ${EXPECTED_RC}, got ${rc}\n"
    "stdout:\n${out}\nstderr:\n${err}")
endif()

if(NOT combined MATCHES "${REGEX}")
  message(FATAL_ERROR
    "output did not match regex:\n  ${REGEX}\n"
    "stdout:\n${out}\nstderr:\n${err}")
endif()
