# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT

add_executable(common_test common_test.cpp)
target_link_libraries(common_test PRIVATE sling_common)
# Kept out of bin/, which holds only the method executables.
set_target_properties(common_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(miner_test miner_test.cpp ../src/miner.cpp)
target_link_libraries(miner_test PRIVATE sling_common)
set_target_properties(miner_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(exclude_test exclude_test.cpp)
target_link_libraries(exclude_test PRIVATE sling_exclude_lib)
set_target_properties(exclude_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME exclude.repeated_queries COMMAND exclude_test)

set(RUN_CHECK ${CMAKE_CURRENT_SOURCE_DIR}/run_check.cmake)

# add_checked_test(NAME RC REGEX CMD ARGS...): asserts both exact exit status
# RC and that combined stdout/stderr matches REGEX.
function(add_checked_test name rc regex)
  add_test(
    NAME ${name}
    COMMAND ${CMAKE_COMMAND} -DEXPECTED_RC=${rc} "-DREGEX=${regex}" -P ${RUN_CHECK} -- ${ARGN}
  )
endfunction()

# add_rejected_tests(NAME RC REGEX COMMAND CMD ARGS... VALUES V...): one checked
# test per value, NAME.1, NAME.2, ..., of CMD with {value} replaced by it.
function(add_rejected_tests name rc regex)
  cmake_parse_arguments(PARSE_ARGV 3 arg "" "" "COMMAND;VALUES")
  set(i 0)
  foreach(value ${arg_VALUES})
    math(EXPR i "${i} + 1")
    string(REPLACE "{value}" "${value}" command "${arg_COMMAND}")
    add_checked_test(${name}.${i} ${rc} "${regex}" ${command})
  endforeach()
endfunction()

function(add_common_test name rc regex)
  add_checked_test(${name} ${rc} "${regex}" $<TARGET_FILE:common_test> ${ARGN})
endfunction()

# Dataset directories written at configure time: name, then the contents of
# genes.txt, tumour.txt, and normal.txt.
set(FIXTURES ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
function(add_fixture name genes tumour normal)
  file(WRITE ${FIXTURES}/${name}/genes.txt "${genes}")
  file(WRITE ${FIXTURES}/${name}/tumour.txt "${tumour}")
  file(WRITE ${FIXTURES}/${name}/normal.txt "${normal}")
endfunction()

# Tumour sample 0 lists gene 2 twice and uses a tab; sample 1 has no
# mutations; the files differ in whether they end with a newline.
add_fixture(valid "g0\ng1\ng2\n" "2 0 2\n\n1\t2" "1\n0 1 2\n")
add_fixture(id_at_limit "g0\ng1\ng2\n" "3\n" "\n")
add_fixture(negative_id "g0\ng1\n" "-1\n" "\n")
add_fixture(signed_id "g0\ng1\n" "+1\n" "\n")
add_fixture(fraction_id "g0\ng1\n" "1.0\n" "\n")
add_fixture(word_id "g0\ng1\n" "0\n0 x\n" "\n")
add_fixture(huge_id "g0\ng1\n" "\n" "18446744073709551616\n")
add_fixture(empty_name "g0\n\ng2\n" "\n" "\n")
add_fixture(repeated_name "g0\ng1\ng0\n" "\n" "\n")
add_fixture(trailing_blank_name "g0\ng1\n\n" "\n" "\n")
add_fixture(no_samples "g0\n" "" "")
add_fixture(overflow_score "g0\n" "\n" "0\n0\n")
set(VALID ${FIXTURES}/valid)

add_common_test(common.unit 0 "all unit checks passed" unit)
add_common_test(common.print 0
  "^load_s=0\\.000000001 query_s=1\\.500000000 results=4 nodes=12 x_s=0\\.250000000\n9 9 0 4\n5 7 2 0 1\n5 7 2 1 3\n5 6 1 0\n$"
  print)
add_checked_test(miner.unit 0 "all miner checks passed" $<TARGET_FILE:miner_test>)

# Loading (exit 0 on valid data, exit 1 on malformed/missing files).
add_common_test(load.valid 0
  "genes=3 tumour=3 normal=2\nT0 len=2: 0 2\nT1 len=0:\nT2 len=2: 1 2\nN0 len=1: 1\nN1 len=3: 0 1 2\n$"
  cli --data ${VALID} --k 1 --hits 1)
add_common_test(load.no_samples 0 "genes=1 tumour=0 normal=0\n$"
  cli --data ${FIXTURES}/no_samples --k 1 --hits 1)
add_common_test(load.id_at_limit 1 "tumour.txt:1: gene id 3 is out of range \\(the dataset has 3 genes\\)"
  cli --data ${FIXTURES}/id_at_limit --k 1 --hits 1)
add_common_test(load.negative_id 1 "tumour.txt:1: '-1' is not a gene id"
  cli --data ${FIXTURES}/negative_id --k 1 --hits 1)
add_common_test(load.signed_id 1 "tumour.txt:1: '\\+1' is not a gene id"
  cli --data ${FIXTURES}/signed_id --k 1 --hits 1)
add_common_test(load.fraction_id 1 "tumour.txt:1: '1\\.0' is not a gene id"
  cli --data ${FIXTURES}/fraction_id --k 1 --hits 1)
add_common_test(load.word_id 1 "tumour.txt:2: 'x' is not a gene id"
  cli --data ${FIXTURES}/word_id --k 1 --hits 1)
add_common_test(load.huge_id 1 "normal.txt:1: '18446744073709551616' is not a gene id"
  cli --data ${FIXTURES}/huge_id --k 1 --hits 1)
add_common_test(load.empty_name 1 "genes.txt:2: empty gene name"
  cli --data ${FIXTURES}/empty_name --k 1 --hits 1)
add_common_test(load.repeated_name 1 "genes.txt:3: gene name 'g0' repeats line 1"
  cli --data ${FIXTURES}/repeated_name --k 1 --hits 1)
add_common_test(load.trailing_blank_name 1 "genes.txt:3: empty gene name"
  cli --data ${FIXTURES}/trailing_blank_name --k 1 --hits 1)
add_common_test(load.missing_dir 1 "cannot open .*/no_such_dir/genes.txt"
  cli --data ${FIXTURES}/no_such_dir --k 1 --hits 1)

# Accepted options, at and around each limit (exit 0).
add_common_test(cli.defaults 0 "k=1 hits=2-2 fp_weight=10 min_score=-inf params=\n"
  cli --data ${VALID} --k 1 --hits 2)
add_common_test(cli.full 0
  "k=7 hits=1-3 fp_weight=0.10000000000000001 min_score=-2.5 params=\\[a=1\\]\\[b=x=y\\]\n"
  cli --hits 1-3 --param b=x=y --data ${VALID} --fp-weight 0.1 --k 7 --min-score -2.5 --param a=1)
add_common_test(cli.weight_zero 0 "fp_weight=0 " cli --data ${VALID} --k 1 --hits 1 --fp-weight 0)
add_common_test(cli.weight_negative_zero 0 "fp_weight=0 " cli --data ${VALID} --k 1 --hits 1 --fp-weight -0)
add_common_test(cli.weight_smallest 0 "fp_weight=4.9406564584124654e-324 "
  cli --data ${VALID} --k 1 --hits 1 --fp-weight 4.9406564584124654e-324)
add_common_test(cli.weight_round_trip 0 "fp_weight=2.7522658610271904 "
  cli --data ${VALID} --k 1 --hits 1 --fp-weight 2.7522658610271904)
add_common_test(cli.weight_exp_plus 0 "fp_weight=100000 "
  cli --data ${VALID} --k 1 --hits 1 --fp-weight 1e+5)
add_common_test(cli.hits_max 0 "hits=1-4294967295 " cli --data ${VALID} --k 1 --hits 1-4294967295)
add_common_test(cli.help 0 "usage: .* --data DIR --k K --hits H\\|H1-H2" cli --help)
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
  add_common_test(cli.k_max 0 "k=18446744073709551615 " cli --data ${VALID} --k 18446744073709551615 --hits 1)
  add_common_test(cli.k_over_max 2 "--k must be a whole number >= 1, got '18446744073709551616'"
    cli --data ${VALID} --k 18446744073709551616 --hits 1)
endif()

# Rejected option values (all exit 2; {empty} is passed as an empty argument).
function(add_rejected_values option regex)
  string(REGEX REPLACE "^--" "" option_name ${option})
  set(args --data ${VALID})
  if(NOT option STREQUAL "--k")
    list(APPEND args --k 1)
  endif()
  if(NOT option STREQUAL "--hits")
    list(APPEND args --hits 1)
  endif()
  add_rejected_tests(cli.rejected_${option_name} 2 "${regex}"
    COMMAND $<TARGET_FILE:common_test> cli ${args} ${option} {value}
    VALUES ${ARGN})
endfunction()
add_rejected_values(--k "--k must be a whole number >= 1" 0 -1 +1 " 1" 1x 1.0 {empty})
add_rejected_values(--hits "--hits must be H or H1-H2 with 1 <= H1 <= H2"
  0 0-2 3-2 2- -3 2-3-4 4294967296 1-4294967296 x 2-x {empty})
add_rejected_values(--fp-weight "--fp-weight must be a finite number >= 0"
  -1 -4.9406564584124654e-324 nan inf -inf 1e400 1e-400 0x1p2 +1 1x " 1" {empty})
add_rejected_values(--min-score "--min-score must be a finite number"
  nan inf -inf 1e400 1e-400 -1e-400 0x1p0 +1 {empty})
add_common_test(cli.param_no_equals 2 "--param expects KEY=VALUE, got 'a'" cli --data ${VALID} --k 1 --hits 1 --param a)
add_common_test(cli.param_no_key 2 "--param expects KEY=VALUE, got '=1'" cli --data ${VALID} --k 1 --hits 1 --param =1)
add_common_test(cli.param_repeated 2 "--param a given more than once"
  cli --data ${VALID} --k 1 --hits 1 --param a=1 --param a=1)
add_common_test(cli.option_repeated 2 "--k given more than once" cli --data ${VALID} --k 1 --hits 1 --k 2)
add_common_test(cli.unknown 2 "unknown option --kk" cli --data ${VALID} --kk 1 --hits 1)
add_common_test(cli.missing_value 2 "missing value for --hits" cli --data ${VALID} --k 1 --hits)
add_common_test(cli.missing_hits 2 "missing required option --hits" cli --data ${VALID} --k 1)
add_common_test(cli.missing_data 2 "missing required option --data" cli --k 1 --hits 1)
add_common_test(cli.empty_data 2 "--data must name a directory" cli --data {empty} --k 1 --hits 1)

# Shared strict --param helpers at and around each limit.
add_common_test(param.keys_none.ok 0 "^ok\n$" param keys_none)
add_common_test(param.keys_none.bad 2 "unknown --param 'x' \\(this executable takes no --param options\\)"
  param keys_none 1)
add_common_test(param.keys_list.empty 0 "^ok\n$" param keys_list)
add_common_test(param.keys_list.ok 0 "^ok\n$" param keys_list beta)
add_common_test(param.keys_list.bad 2 "unknown --param 'gamma' \\(accepted: alpha, beta\\)"
  param keys_list gamma)

add_common_test(param.count.default 0 "^count=5\n$" param count)
add_common_test(param.count.min 0 "^count=2\n$" param count 2)
add_common_test(param.count.max 0 "^count=10\n$" param count 10)
add_common_test(param.count_u64.min 0 "^count=0\n$" param count_u64 0)
add_common_test(param.count_u64.max 0 "^count=18446744073709551615\n$" param count_u64 18446744073709551615)
add_common_test(param.count_u64.over 2 "--param x must be a whole number" param count_u64 18446744073709551616)
add_rejected_tests(param.count.bad 2 "--param x must be a whole number in \\[2, 10\\]"
  COMMAND $<TARGET_FILE:common_test> param count {value}
  VALUES 1 11 0 -1 +2 " 2" 2x 2.0 {empty})

add_common_test(param.real.default 0 "^real=0\\.5\n$" param real)
add_common_test(param.real.min 0 "^real=-1\\.5\n$" param real -1.5)
add_common_test(param.real.max 0 "^real=2\\.5\n$" param real 2.5)
add_common_test(param.real.neg_zero 0 "^real=0\n$" param real -0)
add_common_test(param.real.denorm 0 "^real=4\\.9406564584124654e-324\n$" param real 4.9406564584124654e-324)
add_common_test(param.real_nonneg.zero 0 "^real=0\n$" param real_nonneg -0)
add_common_test(param.real_nonneg.huge 0 "^real=1e\\+308\n$" param real_nonneg 1e308)
add_rejected_tests(param.real.bad 2 "--param x must be a finite number"
  COMMAND $<TARGET_FILE:common_test> param real {value}
  VALUES -1.5000000000000002 2.5000000000000004 nan inf -inf 1e400 1e-400 -1e-400 0x1p0 +1 " 1" 1x {empty})
add_common_test(param.real_nonneg.neg 2 "--param x must be a finite number"
  param real_nonneg -4.9406564584124654e-324)

add_common_test(param.switch.default_false 0 "^switch=0\n$" param switch_false)
add_common_test(param.switch.default_true 0 "^switch=1\n$" param switch_true)
add_common_test(param.switch.zero 0 "^switch=0\n$" param switch_true 0)
add_common_test(param.switch.one 0 "^switch=1\n$" param switch_false 1)
add_rejected_tests(param.switch.bad 2 "--param x must be 0 or 1"
  COMMAND $<TARGET_FILE:common_test> param switch_false {value}
  VALUES 2 -1 01 1abc true false " 1" {empty})

add_common_test(param.choice.default 0 "^choice=score\n$" param choice)
add_common_test(param.choice.support 0 "^choice=support\n$" param choice support)
add_common_test(param.choice.unsupport 0 "^choice=unsupport\n$" param choice unsupport)
add_rejected_tests(param.choice.bad 2 "--param x must be one of \\{score, support, unsupport\\}"
  COMMAND $<TARGET_FILE:common_test> param choice {value}
  VALUES Score "score " bogus {empty})

# bruteforce on datasets small enough to work out by hand.
function(add_bruteforce_test name rc regex)
  add_checked_test(${name} ${rc} "${regex}" $<TARGET_FILE:bruteforce> ${ARGN})
endfunction()

# Four genes; supports (tumour/normal): g0 3/1, g1 3/1, g2 2/1, g3 1/0.
add_fixture(hand "g0\ng1\ng2\ng3\n" "0 1 2\n0 1\n0 2 3\n1\n" "0 1\n2\n")
set(HAND --data ${FIXTURES}/hand)

add_bruteforce_test(bruteforce.all_1_2 0
  "results=10 combinations=10\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n0 0 0 1 3\n-7 3 1 0\n-7 3 1 1\n-8 2 1 0 1\n-8 2 1 2\n$"
  ${HAND} --hits 1-2 --k 100 --fp-weight 10)
add_bruteforce_test(bruteforce.tie_at_k 0
  "results=3 combinations=10\n2 2 0 0 2\n1 1 0 [0-9 ]+\n1 1 0 [0-9 ]+\n$"
  ${HAND} --hits 1-2 --k 3 --fp-weight 10)
add_bruteforce_test(bruteforce.pairs_w0 0
  "results=6 combinations=6\n2 2 1 0 1\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n0 0 0 1 3\n$"
  ${HAND} --hits 2 --k 100 --fp-weight 0)
add_bruteforce_test(bruteforce.all_genes 0 "results=1 combinations=1\n0 0 0 0 1 2 3\n$"
  ${HAND} --hits 4 --k 5 --fp-weight 10)
add_bruteforce_test(bruteforce.beyond_gene_count 0 "results=0 combinations=0\n$"
  ${HAND} --hits 5-6 --k 5 --fp-weight 10)
add_bruteforce_test(bruteforce.largest_range 0 "results=15 combinations=15\n"
  ${HAND} --hits 1-4294967295 --k 100 --fp-weight 10)
add_bruteforce_test(bruteforce.weight_half 0 "results=4 combinations=4\n2\\.5 3 1 0\n2\\.5 3 1 1\n1\\.5 2 1 2\n1 1 0 3\n$"
  ${HAND} --hits 1 --k 4 --fp-weight 0.5)
add_bruteforce_test(bruteforce.weight_inexact 0
  "results=4 combinations=4\n2\\.8999999999999999 3 1 0\n2\\.8999999999999999 3 1 1\n1\\.8999999999999999 2 1 2\n1 1 0 3\n$"
  ${HAND} --hits 1 --k 4 --fp-weight 0.1)
add_bruteforce_test(bruteforce.min_score_0 0
  "results=5 combinations=10\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n$"
  ${HAND} --hits 1-2 --k 100 --fp-weight 10 --min-score 0)
add_bruteforce_test(bruteforce.min_score_1 0 "results=1 combinations=10\n2 2 0 0 2\n$"
  ${HAND} --hits 1-2 --k 100 --fp-weight 10 --min-score 1)
add_bruteforce_test(bruteforce.no_samples 0 "results=1 combinations=1\n0 0 0 0\n$"
  --data ${FIXTURES}/no_samples --hits 1 --k 1)
add_bruteforce_test(bruteforce.overflow_score_kept 0 "results=1 combinations=1\n-inf 0 2 0\n$"
  --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308)
add_bruteforce_test(bruteforce.overflow_score_filtered 0 "results=0 combinations=1\n$"
  --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308 --min-score -1e308)
add_bruteforce_test(bruteforce.param_rejected 2
  "unknown --param 'x' \\(this executable takes no --param options\\)"
  ${HAND} --hits 1 --k 1 --param x=1)

# Covers that span 64-bit words: 130 tumour samples (three words) and 65 normal samples (two).
set(tumour "")
foreach(s RANGE 0 129)
  if(s EQUAL 0 OR s EQUAL 63 OR s EQUAL 64 OR s EQUAL 127 OR s EQUAL 128 OR s EQUAL 129)
    string(APPEND tumour "0 1\n")
  else()
    string(APPEND tumour "0\n")
  endif()
endforeach()
set(normal "")
foreach(s RANGE 0 64)
  if(s EQUAL 64)
    string(APPEND normal "0 1\n")
  else()
    string(APPEND normal "0\n")
  endif()
endforeach()
add_fixture(word_boundaries "g0\ng1\n" "${tumour}" "${normal}")
add_bruteforce_test(bruteforce.word_boundaries 0
  "results=3 combinations=3\n65 130 65 0\n5 6 1 0 1\n5 6 1 1\n$"
  --data ${FIXTURES}/word_boundaries --hits 1-2 --k 10 --fp-weight 1)

# sling and its variants on boundary fixtures and --param validation.
set(HAND_ALL_1_2
  "results=10 .*\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n0 0 0 1 3\n-7 3 1 0\n-7 3 1 1\n-8 2 1 0 1\n-8 2 1 2\n$")
# Excluding g0 leaves the other genes their ids. Its file has a CRLF ending, a
# blank line and a repeated name.
file(WRITE ${FIXTURES}/exclude.txt "g0\r\n\ng0")
file(WRITE ${FIXTURES}/empty.txt "")
file(WRITE ${FIXTURES}/unknown.txt "g0\ng4\n")
set(EXCLUDE $<TARGET_FILE:sling_exclude> ${HAND} --hits 1-2 --k 100)
add_checked_test(exclude.help 0 "--exclude-genes FILE" $<TARGET_FILE:sling_exclude> --help)
add_checked_test(exclude.empty 0 "${HAND_ALL_1_2}" ${EXCLUDE} --exclude-genes ${FIXTURES}/empty.txt)
add_checked_test(exclude.duplicates 0
  "results=6 .*first_width=0 skyline_end=3 excluded_genes=1 widened=3 .*\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n0 0 0 1 3\n-7 3 1 1\n-8 2 1 2\n$"
  ${EXCLUDE} --exclude-genes ${FIXTURES}/exclude.txt)
add_fixture(windows_genes "g0\r\ng1\r\n" "0 1\n" "")
add_checked_test(exclude.windows_names 0 "results=1 .*\n1 1 0 1\n$"
  $<TARGET_FILE:sling_exclude> --data ${FIXTURES}/windows_genes --hits 1 --k 2 --exclude-genes ${FIXTURES}/exclude.txt)
add_checked_test(exclude.cap 0 "first_width=1 skyline_end=3 excluded_genes=1 widened=3 "
  ${EXCLUDE} --exclude-genes ${FIXTURES}/exclude.txt --fp-weight 2)
add_checked_test(exclude.score 0 "first_width=1 skyline_end=3 excluded_genes=1 "
  ${EXCLUDE} --exclude-genes ${FIXTURES}/exclude.txt --fp-weight 0.5)
add_checked_test(exclude.fixed 0 "first_width=2 skyline_end=0 excluded_genes=1 widened=3 "
  ${EXCLUDE} --exclude-genes ${FIXTURES}/exclude.txt --param prefix_genes=2)
add_checked_test(exclude.all 0 "results=0 .*excluded_genes=4 "
  ${EXCLUDE} --exclude-genes ${FIXTURES}/hand/genes.txt)
add_checked_test(exclude.unknown 1 "unknown.txt:2: unknown gene 'g4'"
  ${EXCLUDE} --exclude-genes ${FIXTURES}/unknown.txt)
add_checked_test(exclude.missing 1 "cannot open .*missing.txt"
  ${EXCLUDE} --exclude-genes ${FIXTURES}/missing.txt)
add_checked_test(exclude.no_value 2 "missing value for --exclude-genes" ${EXCLUDE} --exclude-genes)
add_checked_test(exclude.repeated 2 "--exclude-genes given more than once"
  ${EXCLUDE} --exclude-genes a --exclude-genes b)
add_checked_test(sling.rejects_exclusions 2 "unknown option --exclude-genes"
  $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --exclude-genes ${FIXTURES}/exclude.txt)

add_checked_test(sling.all_1_2 0 "${HAND_ALL_1_2}"
  $<TARGET_FILE:sling> ${HAND} --hits 1-2 --k 100 --fp-weight 10)
add_checked_test(sling.largest_range 0 "results=15 "
  $<TARGET_FILE:sling> ${HAND} --hits 1-4294967295 --k 100 --fp-weight 10)
add_checked_test(sling.beyond_gene_count 0 "results=0 "
  $<TARGET_FILE:sling> ${HAND} --hits 4294967295 --k 5 --fp-weight 10)
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
  add_checked_test(sling.k_max 0 "results=15 "
    $<TARGET_FILE:sling> ${HAND} --hits 1-4 --k 18446744073709551615 --fp-weight 10)
  add_checked_test(sling.prefix_max 0 "results=10 "
    $<TARGET_FILE:sling> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --param prefix_genes=18446744073709551615)
  add_checked_test(sling.prefix_over_max 2 "--param prefix_genes must be a whole number"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param prefix_genes=18446744073709551616)
endif()
add_checked_test(sling.prefix_zero 0 "results=10 "
  $<TARGET_FILE:sling> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --param prefix_genes=0)
add_checked_test(sling.prefix_one 0 "results=10 "
  $<TARGET_FILE:sling> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --param prefix_genes=1)
add_checked_test(sling.min_score_0 0
  "results=5 .*\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n$"
  $<TARGET_FILE:sling> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --min-score 0)
add_checked_test(sling.overflow_score_kept 0 "results=1 .*\n-inf 0 2 0\n$"
  $<TARGET_FILE:sling> --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308)
add_checked_test(sling.overflow_score_filtered 0 "results=0 "
  $<TARGET_FILE:sling> --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308 --min-score -1e308)
add_checked_test(sling.word_boundaries 0
  "results=3 .*\n65 130 65 0\n5 6 1 0 1\n5 6 1 1\n$"
  $<TARGET_FILE:sling> --data ${FIXTURES}/word_boundaries --hits 1-2 --k 10 --fp-weight 1)

add_rejected_tests(sling.bad_param 2 "^error: "
  COMMAND $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param {value}
  VALUES prefix_genes=-1 prefix_genes=+1 prefix_genes=1x prefix_genes=)
foreach(switch prefix cslb melb root_order)
  add_checked_test(sling.rejects_switch.${switch} 2
    "^error: --param ${switch} is an ablation switch, which this executable fixes at compile time; sling_ablation reads it\n$"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param ${switch}=0)
endforeach()
if(CMAKE_BUILD_TYPE STREQUAL "Stats")
  add_executable(stats_assert_test stats_assert_test.cpp)
  set_target_properties(stats_assert_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_checked_test(stats.assert_enabled 42 "stats preset enables assertions"
    $<TARGET_FILE:stats_assert_test>)
  add_checked_test(sling.rejects_unknown 2
    "^error: unknown --param 'unknown' \\(accepted: prefix_genes, cover_words\\)\n$"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param unknown=1)
  add_checked_test(stats.cover_words_on 0
    "results=1 .*cover_total_words=1 cover_total_words_t=1 cover_fp_at_empty=[0-9]+ cover_d0_nodes=1 cover_d0_words=1 cover_d0_empty=0 cover_d0_fp=2 cover_d0_wordst=1 cover_d0_emptyt=0 cover_d0_scanned=1 cover_d0_scannedt=1 cover_d0_tp=4 "
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --fp-weight 10 --param cover_words=1)
  add_checked_test(stats.cover_words_widened 0
    "results=10 .*prefix_cover_total_words=1 prefix_cover_total_words_t=1 .*prefix_cover_d0_nodes=1 .*cover_total_words=1 cover_total_words_t=1 .*cover_d0_nodes=1 "
    $<TARGET_FILE:sling> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --param prefix_genes=1 --param cover_words=1)
  add_checked_test(stats.cover_words_off 0
    "^load_s=[^\n]*fp_counted=[0-9]+\n1 1 0 3\n$"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --fp-weight 10 --param cover_words=0)
  add_checked_test(stats.ablation_cover_words_on 0
    "results=1 .*cover_total_words=1 cover_total_words_t=1 "
    $<TARGET_FILE:sling_ablation> ${HAND} --hits 1 --k 1 --fp-weight 10 --param cover_words=1)
  add_checked_test(stats.cover_words_bad_2 2 "--param cover_words must be 0 or 1"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param cover_words=2)
  add_checked_test(stats.cover_words_bad_true 2 "--param cover_words must be 0 or 1"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param cover_words=true)
  add_checked_test(stats.cover_words_bad_empty 2 "--param cover_words must be 0 or 1"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param cover_words=)
else()
  add_checked_test(sling.rejects_cover_words_1 2 "^error: --param cover_words needs the stats build \\(cmake --preset stats\\); this executable does not carry the cover-word counters\n$"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param cover_words=1)
  add_checked_test(sling.rejects_cover_words_0 2 "^error: --param cover_words needs the stats build \\(cmake --preset stats\\); this executable does not carry the cover-word counters\n$"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param cover_words=0)
  add_checked_test(sling.rejects_unknown 2 "^error: unknown --param 'unknown' \\(accepted: prefix_genes\\)\n$"
    $<TARGET_FILE:sling> ${HAND} --hits 1 --k 1 --param unknown=1)
endif()

# Every combination of the ablation switches answers alike.
foreach(prefix 0 1)
  foreach(cslb 0 1)
    foreach(melb 0 1)
      foreach(root_order 0 1)
        add_checked_test(ablation.prefix_${prefix}_cslb_${cslb}_melb_${melb}_root_order_${root_order} 0 "${HAND_ALL_1_2}"
          $<TARGET_FILE:sling_ablation> ${HAND} --hits 1-2 --k 100 --fp-weight 10
          --param prefix=${prefix} --param cslb=${cslb} --param melb=${melb} --param root_order=${root_order})
      endforeach()
    endforeach()
  endforeach()
endforeach()
add_checked_test(ablation.no_bounds_overflow_kept 0 "results=1 .*\n-inf 0 2 0\n$"
  $<TARGET_FILE:sling_ablation> --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308
  --param prefix=0 --param cslb=0 --param melb=0)
# Without the first phase its width is 0, it visits no node and leaves no
# threshold, and widening searches every gene.
add_checked_test(ablation.no_prefix_width 0
  "results=10 .*prefix_theta=-inf phases=2 [^\n]*first_width=0 skyline_end=0 .*prefix_nodes=0 "
  $<TARGET_FILE:sling_ablation> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --param prefix=0)
add_checked_test(ablation.no_prefix_rejects_width 2
  "^error: --param prefix=0 searches no first prefix, so it takes no prefix_genes\n$"
  $<TARGET_FILE:sling_ablation> ${HAND} --hits 1 --k 1 --param prefix=0 --param prefix_genes=2)

# Three genes whose tumour support rises with the gene id. In support order the
# first root holds the answer and ends the search, dropping the other two. In
# input order every gene beats the ones before it, so each is visited.
add_fixture(rising_support "g0\ng1\ng2\n" "0 1 2\n1 2\n2\n" "0\n")
add_checked_test(ablation.root_order_on 0 "results=1 .* nodes=2 .* tp_drops=2 .*\n3 3 0 2\n$"
  $<TARGET_FILE:sling_ablation> --data ${FIXTURES}/rising_support --hits 1 --k 1 --fp-weight 10 --param prefix=0)
add_checked_test(ablation.root_order_off 0 "results=1 .* nodes=4 .* tp_drops=0 .*\n3 3 0 2\n$"
  $<TARGET_FILE:sling_ablation> --data ${FIXTURES}/rising_support --hits 1 --k 1 --fp-weight 10 --param prefix=0
  --param root_order=0)

# Five genes that all three normal samples carry, except g4, which none does:
# every bound on FP has to allow for the one gene that removes them all. With
# --min-score 0 there is a threshold from the start, so a bound that misses g4
# prunes the winning branch at once.
add_fixture(partner_loss "g0\ng1\ng2\ng3\ng4\n"
  "0 1 2 3 4\n0 1 2 3 4\n0 1 2 3 4\n0 1 2 3 4\n0 1 2 3 4\n0 1 2 3\n0 1 2\n0 1\n0\n"
  "0 1 2 3\n0 1 2 3\n0 1 2 3\n")
foreach(params "cslb=0" "melb=0" "cslb=0;melb=0" "prefix=0" "prefix=0;melb=0" "prefix=0;cslb=0;melb=0" "prefix_genes=0;melb=0"
               "root_order=0" "root_order=0;cslb=0;melb=0" "root_order=0;prefix=0;cslb=0;melb=0")
  string(REPLACE ";" "_" name "${params}")
  string(REPLACE "=" "" name "${name}")
  set(args "")
  foreach(param ${params})
    list(APPEND args --param ${param})
  endforeach()
  add_checked_test(ablation.partner_loss.${name} 0 "results=1 .*\n5 5 0 0 1 4\n$"
    $<TARGET_FILE:sling_ablation> --data ${FIXTURES}/partner_loss --hits 3 --k 1 --fp-weight 10 --min-score 0 ${args})
endforeach()

# Four genes that every sample carries, so no triple scores above 5 - 10 * 2.
# The work counters show which bound finds that out. Only triples count, so
# without the first phase g2 and g3 are the roots. With no bound on FP, each
# visits the children that still have a partner (3 in all) and drops all 4
# triples by their exact scores. The common-support bound drops all 2 + 3
# partners at once, but with one extension left below each child it runs only
# while the maximum-extension bound, which skips the 3 children, is off.
add_fixture(common_normals "g0\ng1\ng2\ng3\n"
  "0 1 2 3\n0 1 2 3\n0 1 2 3\n0 1 2 3\n0 1 2 3\n" "0 1 2 3\n0 1 2 3\n")
set(COMMON_NORMALS --data ${FIXTURES}/common_normals --hits 3 --k 1 --fp-weight 10 --min-score 0 --param prefix=0)
add_checked_test(ablation.bounds.none 0
  "results=0 .* nodes=6 offers=0 branch_bound_prunes=4 tp_drops=0 node_floor_prunes=0 "
  $<TARGET_FILE:sling_ablation> ${COMMON_NORMALS} --param cslb=0 --param melb=0)
add_checked_test(ablation.bounds.cslb 0
  "results=0 .* nodes=3 offers=0 branch_bound_prunes=5 tp_drops=0 node_floor_prunes=5 "
  $<TARGET_FILE:sling_ablation> ${COMMON_NORMALS} --param melb=0)
foreach(cslb 0 1)
  add_checked_test(ablation.bounds.melb_cslb_${cslb} 0
    "results=0 .* nodes=3 offers=0 branch_bound_prunes=3 tp_drops=0 node_floor_prunes=0 "
    $<TARGET_FILE:sling_ablation> ${COMMON_NORMALS} --param cslb=${cslb})
endforeach()

add_rejected_tests(ablation.bad_param 2 "^error: "
  COMMAND $<TARGET_FILE:sling_ablation> ${HAND} --hits 1 --k 1 --param {value}
  VALUES prefix=2 prefix=1abc prefix=-1 prefix= prefix=true cslb=01 cslb=2 cslb=true cslb=
    melb=2 melb=true melb= root_order=2 root_order= unknown=1)
if(NOT CMAKE_BUILD_TYPE STREQUAL "Stats")
  add_checked_test(ablation.rejects_cover_words 2 "^error: --param cover_words needs the stats build \\(cmake --preset stats\\); this executable does not carry the cover-word counters\n$"
    $<TARGET_FILE:sling_ablation> ${HAND} --hits 1 --k 1 --param cover_words=1)
endif()

# Fixture exercising byte-table bit compaction across 64-bit word boundaries
# (both exact bits == 64 and cross-word bits > 64 carries across two levels).
# 140 tumour rows:
#   g0: 0..60, 64..69, 120..124 (72)
#   g1: 0..55, 64..71, 122..129 (72)
#   g2: 60, 64, 66, 68, 122, 124, 130 (7)
#   g3: 0..63, 124 (65)
set(compact_tumour "")
foreach(s RANGE 0 139)
  set(row "")
  if((s GREATER_EQUAL 0 AND s LESS_EQUAL 60) OR (s GREATER_EQUAL 64 AND s LESS_EQUAL 69) OR (s GREATER_EQUAL 120 AND s LESS_EQUAL 124))
    string(APPEND row "0 ")
  endif()
  if((s GREATER_EQUAL 0 AND s LESS_EQUAL 55) OR (s GREATER_EQUAL 64 AND s LESS_EQUAL 71) OR (s GREATER_EQUAL 122 AND s LESS_EQUAL 129))
    string(APPEND row "1 ")
  endif()
  if(s EQUAL 60 OR s EQUAL 64 OR s EQUAL 66 OR s EQUAL 68 OR s EQUAL 122 OR s EQUAL 124 OR s EQUAL 130)
    string(APPEND row "2 ")
  endif()
  if((s GREATER_EQUAL 0 AND s LESS_EQUAL 63) OR s EQUAL 124)
    string(APPEND row "3 ")
  endif()
  string(STRIP "${row}" row)
  string(APPEND compact_tumour "${row}\n")
endforeach()
add_fixture(compact_shift "g0\ng1\ng2\ng3\n" "${compact_tumour}" "\n")
set(COMPACT_EXPECTED "results=5 .*\n57 57 0 0 1 3\n5 5 0 0 1 2\n2 2 0 0 2 3\n1 1 0 0 1 2 3\n1 1 0 1 2 3\n$")
add_checked_test(bruteforce.compact_shift 0 "${COMPACT_EXPECTED}"
  $<TARGET_FILE:bruteforce> --data ${FIXTURES}/compact_shift --hits 3-4 --k 10 --fp-weight 0)

# w = 0 frequent itemset baselines: fpgrowth, eclat.
set(HAND_PAIRS_W0_POS "results=5 .*\n2 2 1 0 1\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n$")
set(WB_W0 "results=3 .*\n130 130 65 0\n6 6 1 0 1\n6 6 1 1\n$")

# The tests that hold for both.
foreach(miner fpgrowth eclat)
  add_checked_test(${miner}.pairs_topk 0 "${HAND_PAIRS_W0_POS}"
    $<TARGET_FILE:${miner}> ${HAND} --hits 2 --k 100 --fp-weight 0)
  add_checked_test(${miner}.largest_range 0 "results=11 "
    $<TARGET_FILE:${miner}> ${HAND} --hits 1-4294967295 --k 100 --fp-weight 0)
  add_checked_test(${miner}.beyond_gene_count 0 "results=0 "
    $<TARGET_FILE:${miner}> ${HAND} --hits 4294967295 --k 5 --fp-weight 0)
  add_checked_test(${miner}.no_samples 0 "results=0 "
    $<TARGET_FILE:${miner}> --data ${FIXTURES}/no_samples --hits 1 --k 1 --fp-weight 0)
  add_checked_test(${miner}.word_boundaries 0 "${WB_W0}"
    $<TARGET_FILE:${miner}> --data ${FIXTURES}/word_boundaries --hits 1-2 --k 10 --fp-weight 0)
  add_checked_test(${miner}.compact_shift 0 "${COMPACT_EXPECTED}"
    $<TARGET_FILE:${miner}> --data ${FIXTURES}/compact_shift --hits 3-4 --k 10 --fp-weight 0)
  add_checked_test(${miner}.rejects_w1 2 "supports --fp-weight 0 only"
    $<TARGET_FILE:${miner}> ${HAND} --hits 2 --k 10 --fp-weight 1)
  add_checked_test(${miner}.rejects_wtiny 2 "supports --fp-weight 0 only"
    $<TARGET_FILE:${miner}> ${HAND} --hits 2 --k 10 --fp-weight 1e-300)
  add_checked_test(${miner}.rejects_min_score 2 "does not support --min-score"
    $<TARGET_FILE:${miner}> ${HAND} --hits 2 --k 10 --fp-weight 0 --min-score 0)
  add_checked_test(${miner}.validates_before_load 2 "unknown --param 'bogus'"
    $<TARGET_FILE:${miner}> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --fp-weight 0 --param bogus=1)
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    add_checked_test(${miner}.k_max 0 "results=11 "
      $<TARGET_FILE:${miner}> ${HAND} --hits 1-4 --k 18446744073709551615 --fp-weight 0)
  endif()
endforeach()
add_rejected_tests(fpgrowth.bad_param 2 "^error: "
  COMMAND $<TARGET_FILE:fpgrowth> ${HAND} --hits 1 --k 1 --fp-weight 0 --param {value}
  VALUES item_order=bogus item_order=size_sum perfect=2 perfect=true perfect=
    reorder=01 reorder=desc fim16=1abc tfp=-1 unknown=1)
add_checked_test(eclat.compact_shift_nopex 0 "${COMPACT_EXPECTED}"
  $<TARGET_FILE:eclat> --data ${FIXTURES}/compact_shift --hits 3-4 --k 10 --fp-weight 0 --param perfect=0)
add_rejected_tests(eclat.bad_param 2 "^error: "
  COMMAND $<TARGET_FILE:eclat> ${HAND} --hits 1 --k 1 --fp-weight 0 --param {value}
  VALUES perfect=2 perfect=true perfect= item_order=bogus item_order=sizesum
    reorder=2 reorder=01 reorder=asc reorder= unknown=1)

# The set cover case study (setcover).
set(SETCOVER_HAND_15 "results=2 rounds=2 capped=0 rebuild=0 tumours_covered=4 tumours_total=4 normals_covered=1 normals_total=2 .*build_s=[0-9.]+ maintenance_s=[0-9.]+ setup_s=[0-9.]+ search_s=[0-9.]+\n2 2 0 0 2\n0\\.5 2 1 1\n$")
set(SETCOVER_HAND_15_REBUILD "results=2 rounds=2 capped=0 rebuild=1 tumours_covered=4 tumours_total=4 normals_covered=1 normals_total=2 .*build_s=[0-9.]+ maintenance_s=[0-9.]+ setup_s=[0-9.]+ search_s=[0-9.]+\n2 2 0 0 2\n0\\.5 2 1 1\n$")
add_checked_test(setcover.inplace 0 "${SETCOVER_HAND_15}"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 99 --fp-weight 1.5)
add_checked_test(setcover.rebuild 0 "${SETCOVER_HAND_15_REBUILD}"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param rebuild=1)
# At fp_weight 10 the second query's best combination covers no remaining
# tumour. That query chooses nothing, so it is not a round, and a max_rounds
# it does not reach leaves the cover uncapped.
set(SETCOVER_ZERO_COVER "results=1 rounds=1 capped=0 rebuild=0 tumours_covered=2 tumours_total=4 normals_covered=0 normals_total=2 .*\n2 2 0 0 2\n$")
add_checked_test(setcover.stops_on_zero_cover 0 "${SETCOVER_ZERO_COVER}"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 10)
add_checked_test(setcover.stops_on_zero_cover_max_rounds_2 0 "${SETCOVER_ZERO_COVER}"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 10 --param max_rounds=2)
add_checked_test(setcover.stops_on_zero_cover_rebuild 0
  "results=1 rounds=1 capped=0 rebuild=1 tumours_covered=2 tumours_total=4 normals_covered=0 normals_total=2 .*\n2 2 0 0 2\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 10 --param rebuild=1 --param max_rounds=2)
add_checked_test(setcover.stops_on_zero_cover_trace 0
  "results=1 rounds=1 capped=0 .*round=1 alive=4 score=2 [^\n]*\nround=2 alive=2 score=0 [^\n]*\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 10 --param trace=1)
add_checked_test(setcover.stops_on_zero_cover_max_rounds_1 0
  "results=1 rounds=1 capped=1 rebuild=0 tumours_covered=2 tumours_total=4 .*\n2 2 0 0 2\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 10 --param max_rounds=1)
add_checked_test(setcover.max_rounds_1 0
  "results=1 rounds=1 capped=1 rebuild=0 tumours_covered=2 tumours_total=4 normals_covered=0 normals_total=2 .*\n2 2 0 0 2\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param max_rounds=1)
add_checked_test(setcover.max_rounds_0 0
  "results=0 rounds=0 capped=1 rebuild=0 tumours_covered=0 tumours_total=4 normals_covered=0 normals_total=2 .*\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param max_rounds=0)
add_checked_test(setcover.prefix_genes_1 0 "${SETCOVER_HAND_15}"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param prefix_genes=1)
add_checked_test(setcover.prefix_genes_0 0 "${SETCOVER_HAND_15}"
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param prefix_genes=0)
add_checked_test(setcover.trace 0 "round=1 alive=4 score=2 .*round=2 alive=2 score=0\\.5 "
  $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param trace=1)
add_checked_test(setcover.no_samples 0
  "results=0 rounds=0 capped=0 rebuild=0 tumours_covered=0 tumours_total=0 normals_covered=0 normals_total=0 .*\n$"
  $<TARGET_FILE:setcover> --data ${FIXTURES}/no_samples --hits 1 --k 1 --fp-weight 10)
# No combination has 5 of the 4 genes, so the first query chooses nothing.
add_checked_test(setcover.beyond_gene_count 0
  "results=0 rounds=0 capped=0 rebuild=0 tumours_covered=0 tumours_total=4 .*\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 5 --k 1 --fp-weight 10)
add_checked_test(setcover.beyond_gene_count_max_rounds_1 0
  "results=0 rounds=0 capped=0 rebuild=0 tumours_covered=0 tumours_total=4 .*\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 5 --k 1 --fp-weight 10 --param max_rounds=1)
add_checked_test(setcover.beyond_gene_count_rebuild 0
  "results=0 rounds=0 capped=0 rebuild=1 tumours_covered=0 tumours_total=4 .*\n$"
  $<TARGET_FILE:setcover> ${HAND} --hits 5 --k 1 --fp-weight 10 --param rebuild=1)
add_checked_test(setcover.inplace_word_drop 0
  "results=3 .*rebuild=0 .*\n57 57 0 0 1 3\n4 4 0 0 1 2\n1 1 0 0 2 3\n$"
  $<TARGET_FILE:setcover> --data ${FIXTURES}/compact_shift --hits 3-4 --k 1 --fp-weight 0)
add_checked_test(setcover.rebuild_word_drop 0
  "results=3 .*rebuild=1 .*\n57 57 0 0 1 3\n4 4 0 0 1 2\n1 1 0 0 2 3\n$"
  $<TARGET_FILE:setcover> --data ${FIXTURES}/compact_shift --hits 3-4 --k 1 --fp-weight 0 --param rebuild=1)
add_checked_test(setcover.validates_before_load 2 "unknown --param 'bogus'"
  $<TARGET_FILE:setcover> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --param bogus=1)
foreach(switch prefix cslb melb root_order)
  add_checked_test(setcover.rejects_switch.${switch} 2
    "^error: --param ${switch} is an ablation switch, which this executable fixes at compile time; sling_ablation reads it\n$"
    $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param ${switch}=0)
endforeach()
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
  add_checked_test(setcover.max_rounds_max 0 "${SETCOVER_HAND_15}"
    $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param max_rounds=18446744073709551615)
endif()
if(CMAKE_BUILD_TYPE STREQUAL "Stats")
  add_checked_test(setcover.rejects_unknown 2
    "^error: unknown --param 'unknown' \\(accepted: max_rounds, trace, rebuild, prefix_genes, cover_words\\)\n$"
    $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param unknown=1)
  add_checked_test(setcover.cover_words_on 0 "results=2 .*cover_d0_nodes=2 "
    $<TARGET_FILE:setcover> ${HAND} --hits 1-2 --k 1 --fp-weight 1.5 --param cover_words=1)
  add_checked_test(setcover.cover_words_bad 2 "--param cover_words must be 0 or 1"
    $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param cover_words=2)
else()
  add_checked_test(setcover.rejects_unknown 2
    "^error: unknown --param 'unknown' \\(accepted: max_rounds, trace, rebuild, prefix_genes\\)\n$"
    $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param unknown=1)
  add_checked_test(setcover.rejects_cover_words_1 2
    "^error: --param cover_words needs the stats build \\(cmake --preset stats\\); this executable does not carry the cover-word counters\n$"
    $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param cover_words=1)
  add_checked_test(setcover.rejects_cover_words_0 2
    "^error: --param cover_words needs the stats build \\(cmake --preset stats\\); this executable does not carry the cover-word counters\n$"
    $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param cover_words=0)
endif()
add_rejected_tests(setcover.bad_param 2 "^error: "
  COMMAND $<TARGET_FILE:setcover> ${HAND} --hits 1 --k 1 --param {value}
  VALUES max_rounds=-1 max_rounds=+1 max_rounds=1x max_rounds= max_rounds=99999999999999999999
    rebuild=2 rebuild=01 rebuild=true rebuild= trace=2 trace=yes trace=
    prefix_genes=-1 prefix_genes=abc)

# The GR-MIP case study: its selection model (grmip), tested where HiGHS is
# installed. On the hand fixture, with all 10 combinations of 1-2 genes in the
# pool: only g1 covers tumour sample 3, and it also covers normal sample 0;
# {0 2} covers tumour samples 0 and 2 and no normal sample. So the optimum is
# 4 - 1 = 3 for beta >= 2 (g1 with {0 2}, among others). For beta = 1 it is 2:
# g0 or g1 covers 3 tumour samples and 1 normal sample, and {0 2} covers 2 and
# none. With alpha = 0 and beta = 1, g0 or g1 covers 3. GR-MIP's random pool
# (pool=random) keeps every drawn combination that a tumour sample carries: 9 of
# the 10, all but {1 3}, so the optimum is again 3; with --k 3 it stops at 3,
# and at 5 hits, more than the fixture's 4 genes, it draws none and stops after
# 1,001 draws that add nothing.
if(TARGET grmip)
  set(GRMIP_HAND $<TARGET_FILE:grmip> ${HAND} --hits 1-2 --k 99 --fp-weight 1.5)
  add_checked_test(grmip.beta_1 0 "results=1 .*pool=10 .*mip_status=optimal objective=2 mip_objective=2 "
    ${GRMIP_HAND} --param beta=1)
  add_checked_test(grmip.beta_2 0 "results=2 .*mip_status=optimal objective=3 mip_objective=3 "
    ${GRMIP_HAND} --param beta=2)
  add_checked_test(grmip.defaults 0 "alpha=1 beta=10 time_limit=30 mip_status=optimal objective=3 "
    ${GRMIP_HAND})
  add_checked_test(grmip.alpha_0 0 "results=1 .*mip_status=optimal objective=3 "
    ${GRMIP_HAND} --param alpha=0 --param beta=1)
  add_checked_test(grmip.time_limit_inf 0 "time_limit=inf mip_status=optimal objective=3 "
    ${GRMIP_HAND} --param time_limit=inf)
  add_checked_test(grmip.beta_max 0 "beta=9007199254740992 .*objective=3 "
    ${GRMIP_HAND} --param beta=9007199254740992)
  add_checked_test(grmip.random_pool 0
    "results=[1-9][0-9]* .*pool=9 pool_kind=random .*mip_status=optimal objective=3 .*solution=1 "
    ${GRMIP_HAND} --param pool=random)
  add_checked_test(grmip.random_pool_k 0 "pool=3 pool_kind=random .*mip_status=optimal "
    $<TARGET_FILE:grmip> ${HAND} --hits 1-2 --k 3 --fp-weight 1.5 --param pool=random)
  add_checked_test(grmip.random_pool_none 0 "results=0 .*pool=0 pool_kind=random .*objective=0 "
    $<TARGET_FILE:grmip> ${HAND} --hits 5 --k 99 --fp-weight 1.5 --param pool=random)
  add_checked_test(grmip.random_pool_rejects_min_score 2 "--min-score is not supported with --param pool=random"
    $<TARGET_FILE:grmip> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --min-score 0 --param pool=random)
  add_checked_test(grmip.time_limit_neg_zero 2 "got '-0'"
    $<TARGET_FILE:grmip> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --param time_limit=-0)
  add_checked_test(grmip.topk_pool 0 "pool=10 pool_kind=topk "
    ${GRMIP_HAND} --param pool=topk)
  add_checked_test(grmip.dump_pool_unwritable 1 "error: cannot write "
    ${GRMIP_HAND} --param dump_pool=${FIXTURES}/no_such_dir/pool.txt)
  add_checked_test(grmip.validates_before_load 2 "unknown --param 'bogus'"
    $<TARGET_FILE:grmip> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --param bogus=1)
  add_checked_test(grmip.rejects_unknown 2
    "^error: unknown --param 'unknown' \\(accepted: pool, alpha, beta, time_limit, dump_pool\\)\n$"
    ${GRMIP_HAND} --param unknown=1)
  add_rejected_tests(grmip.bad_param 2 "^error: "
    COMMAND $<TARGET_FILE:grmip> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --param {value}
    VALUES alpha=-1 alpha=abc alpha=inf alpha=nan alpha= alpha=1x beta=0 beta=-1 beta=1.5 beta=
      beta=9007199254740993 time_limit=0 time_limit=-1 time_limit=abc time_limit=Inf
      time_limit=nan time_limit= dump_pool= pool= pool=bogus pool=TopK)
endif()

# LCM 5.3 port (lcm), for every w >= 0, tested when src/lcm.cpp is present.
if(TARGET lcm)
  # At w = 0, a normal-only gene is filled as absent (TP = 0) and then given
  # its true normal count from the normal columns.
  add_checked_test(lcm.normal_only_w0 0 "results=1 .*absent_added=1 .*\n0 0 2 0\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 0)
  add_checked_test(lcm.word_boundaries_w0 0 "${WB_W0}"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/word_boundaries --hits 1-2 --k 10 --fp-weight 0)
  add_fixture(lcm_absent "A\nB\nC\n" "0\n" "0 1\n1 2\n")
  add_fixture(lcm_frac "A\nB\n" "0 1\n" "0 1\n")
  add_fixture(lcm_tol "A\nB\n" "0 1\n" "1\n")
  add_checked_test(lcm.all_1_2 0
    "results=10 .*\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n0 0 0 1 3\n-7 3 1 0\n-7 3 1 1\n-8 2 1 0 1\n-8 2 1 2\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 1-2 --k 100 --fp-weight 10)
  add_checked_test(lcm.tie_at_k 0
    "results=3 .*\n2 2 0 0 2\n1 1 0 [0-9 ]+\n1 1 0 [0-9 ]+\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 1-2 --k 3 --fp-weight 10)
  add_checked_test(lcm.pairs_w0 0
    "results=6 .*\n2 2 1 0 1\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n0 0 0 1 3\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 2 --k 100 --fp-weight 0)
  add_checked_test(lcm.absent_winner 0
    "results=1 .*absent_added=1 .*\n0 0 0 0 2\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/lcm_absent --hits 2 --k 1 --fp-weight 1)
  add_checked_test(lcm.absent_all_pairs 0
    "results=3 .*absent_added=1 .*\n0 0 0 0 2\n-1 0 1 0 1\n-1 0 1 1 2\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/lcm_absent --hits 2 --k 5 --fp-weight 1)
  add_checked_test(lcm.absent_min_score_0 0
    "results=0 .*absent_added=0 .*\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/lcm_absent --hits 2 --k 5 --fp-weight 1 --min-score 0)
  add_checked_test(lcm.fractional_cutoff 0
    "results=1 .*\n0\\.87654359999999998 1 1 0 1\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/lcm_frac --hits 2 --k 1 --fp-weight 0.1234564)
  add_checked_test(lcm.w0_fp_distinct 0
    "results=3 .*\n1 1 0 0\n1 1 0 0 1\n1 1 1 1\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/lcm_tol --hits 1-2 --k 3 --fp-weight 0)
  add_checked_test(lcm.tiny_weight_exact 0
    "results=3 .*\n1 1 0 0\n1 1 0 0 1\n0\\.99999998999999995 1 1 1\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/lcm_tol --hits 1-2 --k 3 --fp-weight 1e-8)
  add_checked_test(lcm.all_genes 0 "results=1 .*\n0 0 0 0 1 2 3\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 4 --k 5 --fp-weight 10)
  add_checked_test(lcm.beyond_gene_count 0 "results=0 .*\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 5-6 --k 5 --fp-weight 10)
  add_checked_test(lcm.largest_range 0 "results=15 "
    $<TARGET_FILE:lcm> ${HAND} --hits 1-4294967295 --k 100 --fp-weight 10)
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    add_checked_test(lcm.k_max 0 "results=10 "
      $<TARGET_FILE:lcm> ${HAND} --hits 1-2 --k 18446744073709551615 --fp-weight 10)
  endif()
  add_checked_test(lcm.no_samples 0 "results=1 .*absent_added=1 .*\n0 0 0 0\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/no_samples --hits 1 --k 10 --fp-weight 10)
  add_checked_test(lcm.overflow_score 0 "results=1 .*\n-inf 0 2 0\n$"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308)
  add_checked_test(lcm.overflow_score_min 0 "results=0 "
    $<TARGET_FILE:lcm> --data ${FIXTURES}/overflow_score --hits 1 --k 1 --fp-weight 1e308 --min-score -1e308)
  add_checked_test(lcm.min_score_0 0
    "results=5 .*\n2 2 0 0 2\n1 1 0 0 3\n1 1 0 1 2\n1 1 0 2 3\n1 1 0 3\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --min-score 0)
  add_checked_test(lcm.min_score_1 0 "results=1 .*\n2 2 0 0 2\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 1-2 --k 100 --fp-weight 10 --min-score 1)
  add_checked_test(lcm.rejects_param 2
    "^error: unknown --param 'foo' \\(this executable takes no --param options\\)\n$"
    $<TARGET_FILE:lcm> ${HAND} --hits 1 --k 1 --param foo=1)
  add_checked_test(lcm.validates_before_load 2
    "unknown --param 'foo'"
    $<TARGET_FILE:lcm> --data ${FIXTURES}/no_such_dir --hits 1 --k 1 --param foo=1)
endif()
