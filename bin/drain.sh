#!/usr/bin/env bash
# Work the backlog down with both queues running at once.
#
#   bin/drain.sh start [stage...]   launch, detached; survives closing the shell
#   bin/drain.sh status             what is running, and what is left
#   bin/drain.sh watch [stage]      follow the logs (Ctrl-C just stops watching)
#   bin/drain.sh stop [stage...]    stop after the current meeting finishes
#
# Three loops, because the stages block on completely different things: audio is
# ffmpeg on the CPU, transcribe is GPU-bound, report is bound by the account
# limit. They hold separate locks and merge their state writes, so none waits
# for another - transcribe picks up each mp3 as audio finishes it.
#
# audio and transcribe share stems, unlike transcribe and report. That is safe
# here only because every pass is a FRESH process that re-reads state from disk,
# and because a stage globs its inputs once at pass start: a file audio finishes
# mid-pass is simply picked up by the next one. Do not "optimise" this into one
# long-lived process that re-globs, or a stale in-memory entry will drop `audio`
# from a stem's completed list.
#
# Each loop restarts its stage after every pass. That is the point of the
# wrapper: a transcribe run that is killed mid-meeting - OOM, WSL shutting down,
# the machine sleeping - otherwise leaves the queue stopped until someone
# notices. Nothing is lost when that happens, because work is recorded per
# meeting and an interrupted one simply has no state entry yet.

set -uo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
LOGDIR="$ROOT/_state/logs"
ALL_STAGES=(audio transcribe report)

# Seconds to wait between passes. Transcribe retries quickly because a pass that
# ends early usually means it was killed. Report waits longer because the usual
# reason it stops is the account limit, and hammering that just logs failures.
gap_for() { case "$1" in audio) echo 60 ;; transcribe) echo 60 ;; report) echo 300 ;; *) echo 120 ;; esac; }

pidfile() { echo "$ROOT/_state/drain.$1.pid"; }
logfile() { echo "$LOGDIR/drain-$1.log"; }

running() {
    local pf; pf=$(pidfile "$1")
    [[ -f "$pf" ]] && kill -0 "$(cat "$pf")" 2>/dev/null
}

start_one() {
    local stage=$1 pf lf gap
    pf=$(pidfile "$stage"); lf=$(logfile "$stage"); gap=$(gap_for "$stage")

    if running "$stage"; then
        echo "  $stage: already running (pid $(cat "$pf"))"
        return
    fi
    mkdir -p "$LOGDIR"

    # setsid: its own process group, so stopping kills the loop and whatever
    # pass it is in the middle of, and neither dies with the parent shell.
    setsid nohup bash -c '
        stage="$1"; gap="$2"; root="$3"
        trap "echo \"=== $(date "+%F %T") stopping $stage ===\"; exit 0" TERM INT
        while true; do
            echo "=== $(date "+%F %T") $stage: pass starting ==="
            "$root/bin/run.sh" --stage "$stage"; rc=$?
            echo "=== $(date "+%F %T") $stage: pass ended (exit $rc), next in ${gap}s ==="
            sleep "$gap" &
            wait $!
        done' _ "$stage" "$gap" "$ROOT" >>"$lf" 2>&1 &

    echo $! >"$pf"
    echo "  $stage: started (pid $(cat "$pf")) -> $lf"
}

stop_one() {
    local stage=$1 pf pid
    pf=$(pidfile "$stage")
    if ! running "$stage"; then
        echo "  $stage: not running"
        rm -f "$pf"
        return
    fi
    pid=$(cat "$pf")
    # Negative pid = the whole process group, so the run.sh pass goes too.
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
    rm -f "$pf"
    echo "  $stage: stopped (pid $pid)"
}

cmd=${1:-status}; shift || true
stages=("$@"); [[ ${#stages[@]} -eq 0 ]] && stages=("${ALL_STAGES[@]}")

case "$cmd" in
    start)
        echo "starting:"
        for s in "${stages[@]}"; do start_one "$s"; done
        echo
        echo "follow with:  $0 watch          stop with:  $0 stop"
        ;;
    stop)
        echo "stopping:"
        for s in "${stages[@]}"; do stop_one "$s"; done
        ;;
    status)
        echo "drain loops:"
        for s in "${ALL_STAGES[@]}"; do
            if running "$s"; then
                echo "  $s: running (pid $(cat "$(pidfile "$s")"))"
            else
                echo "  $s: stopped"
            fi
        done
        echo
        "$ROOT/bin/run.sh" --status
        ;;
    watch)
        files=(); for s in "${stages[@]}"; do files+=("$(logfile "$s")"); done
        echo "following ${files[*]} - Ctrl-C stops watching, not the work"
        tail -n 20 -F "${files[@]}"
        ;;
    *)
        sed -n '2,16p' "$0" | sed 's/^# \?//'
        exit 1
        ;;
esac
