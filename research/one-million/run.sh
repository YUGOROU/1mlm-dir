#!/usr/bin/env bash
# Run from a fresh copy when reproducing experiments. Some commands replace
# result files in this copy. No uploads, accounts or schedulers are used.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export M1_UPSTREAM="${M1_UPSTREAM:-$PWD/work/upstream}"
export M1_HF="${M1_HF:-$PWD/work/hf}"
export PYTHONPATH="$PWD:$M1_UPSTREAM/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-python}"
public_model=(--upstream "$M1_UPSTREAM" --ckpt "$M1_HF/checkpoint-v02.pt")
replicas=(work/replicate/scan-small-ASRV-ASRV-r1-s{15,16,17}.pt)
readers=(work/dialogue/scan-full-ASRV-ASRV-r1-s{31,32,33}.pt)
usefull=(--size full --steps 2400 --batch 24 --seeds 31 32 33 --log 600 --dev 64)
japanese=(work/spoken/{base,shift,pointer}-r1-71-{human,post}.pt)
names=(work/binding/{varspan,span}-s95.pt)
expanded=(work/paragraphs/{local,stream}-s99.pt)
counted=(work/recurrence/plan-{1,112}.pt)
revised=(work/revision/{prefix,balanced,continue}-s97.pt)

function run_python {
    if [[ "${DRY_RUN:-0}" = 1 ]]; then
        printf '%q ' "$python_bin" "$@"
        printf '\n'
    else
        "$python_bin" "$@"
    fi
}
function run_module {
    local mod="$1"
    shift
    run_python -u -m "lab.$mod" "$@"
}

function run_experiment {
  local group="$1" v f
  printf '\n[%s]\n' "$group"
  case "$group" in
  check)
    run_python scripts/validate_research_contract.py research-contract.yaml
    run_python -m pytest -q tests
    run_python scripts/verify_bundle.py
    ;;
  demo)
    run_module chat --trace
    ;;
  sources)
    run_python scripts/sources.py
    ;;
  release)
    run_module audit "${public_model[@]}"
    run_module symmetry "${public_model[@]}"
    run_module roles "${public_model[@]}"
    run_module roles "${public_model[@]}" --rows 10000 --out results/roles_full.json
    run_module free_roles "${public_model[@]}"
    ;;
  wsp)
    run_module wsp --save work/wsp
    run_module wsp --save work/wsp --designs learn old x4 input output --seeds 1 2
    run_module marker_recovery --seeds 0 1 2
    ;;
  pilot)
    run_module experiment --size small --seeds 14 --steps 1400 --batch 24 --log 200 --dev 64 --work work/pilot --out results/pilot
    run_module evaluate work/pilot/scan-small-ASRV-ASRV-r1-s14.pt --seed 2211 --n 128 --out results/pilot-eval --verify
    run_module edit work/pilot/scan-small-ASRV-ASRV-r1-s14.pt
    run_module experiment --size micro --proxy --seeds 18 --grammar ASRV-ASRV ASRV-VRSA --steps 288 --batch 12 --log 96 --dev 32 --work work/pilot --out results/pilot
    ;;
  small)
    run_module experiment --size small --seeds 15 16 17 --steps 1400 --batch 24 --log 350 --dev 64 --work work/replicate --out results/replicate
    ;;
  history)
    run_module stress "${replicas[@]}" --seed 97221 --n 128 --trace --out results/length-small
    run_module sessions "${replicas[0]}" --methods base scale1.5 --seed 861044 --n 48 --openers 256 --out results/sessions-dev
    run_module repair "${replicas[0]}"
    run_module repair "${replicas[@]}" --seed 861099 --n 128 --corrections none mean quiet --methods length --tests train cross novel quote gap20 --out results/repair
    run_module neutral "${replicas[@]}"
    run_module replay "${replicas[@]}"
    run_module trust
    run_module trust --methods quiet speaker_quiet mixed --seed 861237 --out results/speaker
    run_module deixis
    ;;
  duration)
    run_module experiment --kind scan repeat --size small --seeds 41 42 43 --steps 1400 --batch 24 --log 700 --dev 64 --work work/duration --out results/duration
    run_module stress work/duration/*.pt --seed 98221 --n 128 --methods base scale1.5 length --out results/duration-length
    run_module evaluate work/duration/*.pt --n 128 --out results/duration-standard --seed 98133 --label test --verify
    ;;
  full)
    run_module experiment "${usefull[@]}" --kind scan soft learn soft_learn order_learn nocopy
    run_module experiment "${usefull[@]}" --kind scan --loops 2
    run_module experiment "${usefull[@]}" --kind flatcopy flat
    ;;
  fulltest)
    run_module evaluate work/dialogue/*-full-*.pt --n 256 --seed 97133 --out results/test --label test --verify
    run_module stress "${readers[@]}" --seed 97221 --n 128 --methods base length scale1.5 trim0.03 --out results/length-full
    run_module stress "${readers[@]}" --seed 97221 --n 128 --methods base no_pointer no_order no_scan no_codes no_recent --gaps --controls common multi cross novel quote ellipsis list8 list16 long_context first now inert distant --out results/ablate
    run_module sessions "${readers[@]}" --seed 861099 --tests train novel --methods base length --n 128 --openers 512 --out results/sessions-full
    ;;
  direction)
    run_module experiment "${usefull[@]}" --kind twoway --out results/twoway --work work/twoway
    run_module evaluate work/twoway/*.pt "${readers[@]}" --seed 97135 --n 256 --label test --verify --out results/twoway-test
    run_module heads "${readers[@]}" work/twoway/*.pt
    run_module reverse "${readers[@]}"
    ;;
  search)
    run_module search
    run_module search --confirm
    run_python scripts/search_stats.py --search-only
    ;;
  transfer)
    run_module transfer
    run_python scripts/search_stats.py
    run_module reverse work/transfer/*.pt --batch 16 --n 64 --seed 97137 --tests first now multi list8 list16 --out results/reverse-transfer
    ;;
  marking)
    run_module marking
    run_module marking --confirm
    run_module conditional
    run_module conditional --confirm
    ;;
  corpus)
    run_module corpora --download
    ;;
  spoken)
    run_module train_spoken --snapshot 4096
    run_module eval_spoken "${japanese[@]}" --split test --out results/spoken-eval
    run_module raw_joint --audit --spoken "${japanese[@]}" --only frame
    run_python scripts/raw_stats.py
    ;;
  retention)
    run_module retaining
    run_module eval_spoken work/retaining/*.pt --only real short long delayed --split test --out results/retaining-eval
    run_module eval_spoken work/spoken/shift-r1-71-post.pt work/retaining/*.pt --only real delayed --split dev --out results/retaining-dev
    run_module real_words "${japanese[@]}" work/retaining/*.pt
    run_python scripts/raw_stats.py --extra --speakers
    ;;
  echo)
    run_module calibrate_echo
    ;;
  joint)
    run_module train_joint
    run_module assemble
    ;;
  japanese)
    run_module eval_joint work/joint/joint81-post.pt --n 32 --scene-n 48 --examples --out results/joint-dev
    run_module lexedit work/joint/joint81-post.pt --n 96
    run_module lexedit work/joint/joint81-post.pt --n 192 --seed 861099 --methods none subject role reverse --out results/lex --modes novel train
    run_module eval_joint work/joint/shared.pt --n 96 --scene-n 120 --tests train quote novel cross titles unseen --seed 861099 --examples --out results/joint-test
    run_module eval_joint work/joint/joint81-post.pt --n 96 --scene-n 120 --tests train quote novel cross titles unseen --seed 861099 --examples --out results/joint-test --splits
    run_module train_adapter
    run_module eval_adapter work/joint/shared.pt work/adapter/{original,varied,full}-s96.pt
    ;;
  days)
    run_module train_days
    run_module eval_days work/days/{agenda,text}-s92.pt --out results/days-test --seed 861192 --n 120
    ;;
  revisions)
    run_module train_revision
    run_module train_recurrence
    for v in latest all last3; do
      run_module eval_days work/days/agenda-s92.pt "${revised[@]}" --view "$v" --tasks revise --n 48 --out "results/revision-dev/$v"
      run_module eval_days work/days/agenda-s92.pt "${revised[@]}" "${counted[@]}" --view "$v" --tasks revise --n 120 --seed 861292 --out "results/revision-test/$v"
    done
    run_module eval_days work/recurrence/*.pt --view latest --tasks revise --n 48 --out results/recurrence-dev/latest
    for v in summary latest; do
      for f in address all; do
        run_module eval_days "${counted[@]}" work/days/agenda-s92.pt --view "$v" --focus "$f" --tasks revise twice --n 48 --out "results/recur-view/$v-$f"
      done
    done
    run_module train_revision --modes weighted uniform --out results/choice --work work/choice
    for v in latest summary; do
      f=revise
      if [[ "$v" = summary ]]; then f=twice; fi
      run_module eval_days work/days/agenda-s92.pt work/revision/{prefix,balanced}-s97.pt work/choice/{weighted,uniform}-s97.pt work/recurrence/plan-112.pt --view "$v" --tasks "$f" --seed 861303 --n 120 --out "results/choice-test/$v"
    done
    ;;
  names)
    run_module train_open
    run_module eval_open work/open/{memo,literal}-s95.pt
    run_module train_binding
    run_module eval_open "${names[@]}"
    run_module alias_probe "${names[0]}"
    ;;
  topics)
    run_module interleave "${names[0]}" --seed 838135 --n 12 --topics 2 4 --out results/interleave-dev
    run_module interleave "${names[0]}" work/open/memo-s95.pt
    run_module interleave work/open/literal-s95.pt --methods all
    run_module train_switch
    for v in switch all; do
      run_module interleave "work/switch/$v-s103.pt" --seed 838360 --n 48 --methods "$v" --topics 1 2 3 4 --out results/switch-test
    done
    run_module interleave work/switch/{switch,all}-s103.pt --seed 838391 --n 48 --methods switch all recent address --topics 2 4 --out results/switch-cross
    ;;
  followup)
    local focus_models=(work/recurrence/plan-112.pt work/days/agenda-s92.pt work/recurrence/plan-1.pt work/revision/balanced-s97.pt)
    for v in reopen latest summary; do
      run_module eval_days "${focus_models[@]}" --seed 861326 --n 120 --view "$v" --focus address --tasks revise twice --out "results/reopen/$v"
      run_module followup "${focus_models[@]}" --view "$v" --out "results/followup/$v"
    done
    ;;
  wording)
    run_module authored work/binding/varspan-s95.pt work/open/memo-s95.pt work/open/literal-s95.pt
    run_module train_variety
    for v in weighted varied plain; do
      local checkpoint="work/variety/$v-s107"
      run_module authored "$checkpoint.pt" --input-hashes "$checkpoint.input.sha256"
      run_module eval_open "$checkpoint.pt" --seed 838470 --n 48 --modes held foreign paraphrase --user-only --out results/variety-open
      run_module eval_joint "$checkpoint.pt" --tests --splits train unseen --scenes single --scene-n 120 --seed 838470 --out results/variety-choices
    done
    ;;
  paragraphs)
    run_module train_paragraphs
    run_module eval_paragraphs "${expanded[@]}"
    ;;
  outline)
    run_module train_outline
    run_module eval_paragraphs work/outline/{split,rotated,ordinary}-s113.pt --n 64 --seed 872257 --out results/outline-test
    run_module eval_days work/outline/{split,rotated,ordinary}-s113.pt --n 64 --seed 872257 --tasks regular pair reword --out results/outline-short
    ;;
  activities)
    run_module eval_habits work/binding/varspan-s95.pt --modes written --n 20 --out results/habits-base
    run_module train_habits
    run_module eval_habits work/habits/habit-{note,text}-s109.pt
    ;;
  gain)
    run_module cross_gain
    run_module eval_habits work/habits/habit-note-s109.pt work/cross-gain/{direct-1,direct-112,local-1,local-112}.pt --n 48 --seed 845381 --modes held novel shift newwords written --out results/cross-gain-test
    run_module repeat_interval
    ;;
  compare-proxy)
    run_module comparison_proxy --names GRB.GRB.011 RGB.RGB.111 RGB.BGR.000 BGR.BGR.011 --steps 192 --seed 119 --log 1 --out work/probe
    run_module comparison_proxy --steps 448 --names GRB.GRB.001 GRB.GRB.011 RGB.GRB.101 BGR.GBR.111 RGB.RGB.111 --seed 120 --log 1 --out work/probe
    run_module comparison_proxy --seed 121 --resume
    run_module comparison_rl
    run_module comparison_proxy --seed 122 --resume
    run_module comparison_rl --test results/compare-proxy/shift-s122.json
    run_module search_distinct --original
    ;;
  mixed)
    run_module eval_stories work/habits/habit-note-s109.pt work/binding/varspan-s95.pt --modes written --out results/stories-base
    run_module train_combined
    local mid=work/combined/combined-s127-6144
    local mixed=work/combined/combined-s127
    run_module eval_stories "$mid.pt" --modes written new reword --seed 847291 --n 12 --out results/mid-stories
    run_module eval_habits "$mid.pt" --modes written novel newwords --seed 847291 --n 12 --out results/mid-habits
    run_module authored "$mid.pt" --input-hashes "$mid.input.sha256" --out results/mid-authored
    run_module eval_stories "$mixed.pt"
    run_module eval_habits "$mixed.pt" --out results/mixed-habits
    run_module authored "$mixed.pt" --input-hashes "$mixed.input.sha256" --out results/mixed-authored
    run_module eval_days "$mixed.pt" --n 64 --tasks regular revise twice reword unseen pair --out results/mixed-days
    run_module eval_paragraphs "$mixed.pt" --out results/mixed-long
    run_module interleave "$mixed.pt" --topics 1 2 4 --methods switch --n 32 --out results/mixed-switch
    ;;
  compare)
    run_module train_compare --languages GRB.GRB.011 GRB.GRB.101 RGB.GBR.101 RBG.BRG.000
    run_module eval_compare work/compare/compare-{GRB.GRB.011,GRB.GRB.101,RGB.GBR.101,RBG.BRG.000}-s131.pt
    ;;
  compare-views)
    run_module eval_binding_swap work/compare/compare-GRB.GRB.011-s131.pt --views serial recent intent
    run_module eval_binding_swap work/compare/compare-GRB.GRB.011-s131.pt --views serial cap bridge point --seed 858681 --out results/compare-cap
    run_module train_compare --views intent factor
    run_module eval_binding_swap work/compare/compare-GRB.GRB.011-s131-{intent,factor}.pt
    ;;
  bits)
    run_module train_bits --modes human constant shuffle latent
    run_module eval_bits work/open-bits/{human,constant,shuffle,latent}-s139.pt
    ;;
  grid)
    for kind in shift pointer; do
      for trial_seed in 141 142; do
        run_module comparison_proxy --seed "$trial_seed" --mode "$kind" --resume
      done
    done
    run_module search_distinct
    ;;
  # additional commands
  *)
    printf '%s\n' "Unknown experiment: $group. See README.md for available commands." >&2
    exit 2
    ;;
  esac
}

if [[ $# -eq 0 ]]; then set -- check; fi
for task in "$@"; do
    run_experiment "$task"
done
