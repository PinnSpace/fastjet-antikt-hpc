# redirect to subdirectories
SUBDIRS = src include plugins tools example fortran_wrapper doc compiler-tests
if BUILD_PYEXT
SUBDIRS += pyinterface
endif

# install the fastjet-config script in the bin directory
bin_SCRIPTS = fastjet-config

# tests done using make check
TEST_ENVIRONMENT = $(SHELL)
TESTS = test-compare.sh

# local macros for aclocal
ACLOCAL_AMFLAGS = -I m4 --install

# additional files we need in the distribution
EXTRA_DIST = test-compare.sh makefile.static test-static.sh test-script-output-orig.txt Doxyfile INSTALL.md INSTALL-autotools BUGS

# AX_PREFIX_CONFIG_H leaves some files undeleted after a make distclean
#
# we could use DISTCLEAN=... here but this would also overwrite the defaults
# So, instead, we use the (apparently recommended) -local target to extend
# the default behaviour
distclean-local: distclean-ax-prefix-config-h
distclean-ax-prefix-config-h:
	rm -f _configs.sed include/fastjet/config_auto.h

# things related to CMake
EXTRA_DIST += CMakeLists.txt Config.cmake.in config-cmake.hh.in 
EXTRA_DIST += \
	testsuite/CMakeLists.txt testsuite/CmdLine.cc \
	testsuite/PJtiming.cc testsuite/README testsuite/TestBase.hh \
	testsuite/TestEEDotCross.hh testsuite/TestGrids.hh \
	testsuite/TestGroomerAreas.hh testsuite/TestPseudoJet.hh \
	testsuite/TestRecombiners.hh testsuite/TestSpecialEvents.hh \
	testsuite/TestSubStructure.hh testsuite/TestThreadsBase.hh \
	testsuite/cs_delete_self.cc testsuite/mkcxx.pl testsuite/mkmk \
	testsuite/run-all.sh testsuite/run_tests.cc \
	testsuite/thread_safety_tests.cc \
	testsuite/BruteForceCheck.hh testsuite/TestTilingEdgeCases.hh \
	testsuite/TestLazyAdaptiveLargeR.hh testsuite/TestTransferFromSequence.hh \
	testsuite/special-events/2015-02-infinite-loop-simplified.txt \
	testsuite/special-events/2015-02-out-of-bounds-reduced.txt
