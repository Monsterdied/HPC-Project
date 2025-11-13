#!/usr/bin/env gnuplot -p
set grid

splot "b.gnuplot" with lines, \
      "initial_condition.gnuplot" with lines, \
      "solution.gnuplot" with lines linecolor "orange"
