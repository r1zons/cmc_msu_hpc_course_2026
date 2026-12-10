#!/bin/bash
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
trap 'status=$?; printf "exit_status=%s\n" "$status" > orchestration.status' EXIT

wait_for_jobs() {
    local pending active job
    while true; do
        active=$(squeue -h -u "$(id -un)" -o '%F')
        pending=0
        for job in "$@"; do
            if grep -Fxq "$job" <<< "$active"; then
                pending=1
                break
            fi
        done
        [[ $pending == 1 ]] || break
        sleep 30
    done
    # Give Slurm accounting time to finish writing terminal records.
    sleep 15
}

pilot_ids=$(awk 'NR > 1 {print $3}' fixed-preflight-submissions.tsv)
mapfile -t pilots <<< "$pilot_ids"
[[ ${#pilots[@]} == 3 ]]
printf 'Waiting for pilots %s\n' "${pilots[*]}"
wait_for_jobs "${pilots[@]}"
printf 'Validating pilots and starting the main campaign\n'
python3 -c 'from collect import accounting, pilot_rows, verify_pilots; pilots = pilot_rows(); results = verify_pilots(accounting([row["job_id"] for row in pilots]), pilots); print("validated pilots:", [row["job_id"] for row in results])'
python3 campaign.py submit "${pilots[@]:0:2}"
python3 campaign.py serial
(
    cd experiments
    python3 experiments.py submit
)

production_ids=$(awk -F, '$4 ~ /^submitted/ {print $2}' submissions.csv)
experiment_ids=$(awk -F, 'NR > 1 {print $2}' experiments/experiment-submissions.csv)
mapfile -t production <<< "$production_ids"
mapfile -t experiment_jobs <<< "$experiment_ids"
serial=$(cat serial-job-id.txt)
printf 'Waiting for %s arrays, the serial reference and %s experiment jobs\n' \
    "${#production[@]}" "${#experiment_jobs[@]}"
wait_for_jobs "${production[@]}" "$serial" "${experiment_jobs[@]}"

main_status=0
python3 collect.py results-first || main_status=$?
experiment_status=0
(cd experiments; python3 experiments.py collect results-first) || experiment_status=$?
if [[ $main_status != 0 ]]; then
    # Identify terminal attempts with no validated measurement.
    python3 campaign.py retry
    retry_ids=$(awk -F, '$4 ~ /^submitted/ {print $2}' submissions.csv)
    mapfile -t production <<< "$retry_ids"
    wait_for_jobs "${production[@]}"
    main_status=0
    python3 collect.py results-retry || main_status=$?
fi
serial_status=1
if [[ -s results-first/serial.csv || -s results-retry/serial.csv ]]; then
    serial_status=0
fi
printf 'collection_status main=%s serial=%s experiments=%s\n' \
    "$main_status" "$serial_status" "$experiment_status"
[[ $main_status == 0 && $serial_status == 0 && $experiment_status == 0 ]]
