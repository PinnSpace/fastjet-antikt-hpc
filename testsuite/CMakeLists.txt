add_executable(fastjet_run_tests run_tests.cc CmdLine.cc)
target_include_directories(fastjet_run_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/plugins/GridJet
)
target_link_libraries(fastjet_run_tests PRIVATE fastjettools fastjet)
if (FASTJET_ENABLE_PLUGIN_GRIDJET)
  target_compile_definitions(fastjet_run_tests PRIVATE FASTJET_TESTSUITE_HAVE_GRIDJET)
  target_link_libraries(fastjet_run_tests PRIVATE fastjetplugins)
endif()
add_test(NAME testsuite_run_tests COMMAND fastjet_run_tests)
set_tests_properties(testsuite_run_tests PROPERTIES
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(fastjet_PJtiming PJtiming.cc CmdLine.cc)
target_include_directories(fastjet_PJtiming PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fastjet_PJtiming PRIVATE fastjet)
add_test(NAME testsuite_PJtiming COMMAND fastjet_PJtiming -n 1 -sz 1000)

add_executable(fastjet_cs_delete_self cs_delete_self.cc)
target_link_libraries(fastjet_cs_delete_self PRIVATE fastjet)
if (UNIX)
  add_test(
    NAME testsuite_cs_delete_self
    COMMAND sh -c "$<TARGET_FILE:fastjet_cs_delete_self> < '${PROJECT_SOURCE_DIR}/example/data/single-event.dat'"
  )
endif()

if (FASTJET_HAVE_THREAD_SAFETY)
  find_package(Threads REQUIRED)
  add_executable(fastjet_thread_safety_tests thread_safety_tests.cc CmdLine.cc)
  target_include_directories(fastjet_thread_safety_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(fastjet_thread_safety_tests PRIVATE fastjettools fastjet Threads::Threads)
  add_test(NAME testsuite_thread_safety COMMAND fastjet_thread_safety_tests)
endif()
