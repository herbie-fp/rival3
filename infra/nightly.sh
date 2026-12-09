#!/bin/bash
set -e -x

REPORTDIR="report"
export PATH=~/.cargo/bin:$PATH

function clean {
  if [ -d "$REPORTDIR" ]; then
    rm -r "$REPORTDIR"
  fi
  mkdir -p "$REPORTDIR"
}

clean
mkdir -p "$REPORTDIR/early-exit" "$REPORTDIR/no-early-exit"
rustup update
make install
rm -rf dump-rival
tar xJf infra/points.tar.xz
racket -y infra/time.rkt --dir "$REPORTDIR" --profile profile.json dump-rival

function generate_plots {
  local timeline="$1"
  local output="$2"
  python3 infra/ratio_plot.py -t "$timeline" -o "$output"
  python3 infra/point_graph.py -t "$timeline" -o "$output"
  python3 infra/histograms.py -t "$timeline" -o "$output"
  python3 infra/cnt_per_iters_plot.py -t "$timeline" -o "$output"
  python3 infra/repeats_plot.py -t "$timeline" -o "$output"
  python3 infra/density_plot.py -t "$timeline" -o "$output"
}

generate_plots "$REPORTDIR/timeline-early-exit.json" "$REPORTDIR/early-exit"
generate_plots "$REPORTDIR/timeline-no-early-exit.json" "$REPORTDIR/no-early-exit"
cp profile.json "$REPORTDIR"/profile.json
cp infra/profile.js "$REPORTDIR"/profile.js
