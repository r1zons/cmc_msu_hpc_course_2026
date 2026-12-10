#!/bin/bash
set -euo pipefail
set -o noclobber
exec 3>"${1:-fixed-preflight-submissions.tsv}"
printf 'layout\tnodes\tjob_id\n' >&3
for spec in '1 2 10 128 20' '2 3 10 128 20' '2 2 1 8 5'; do
    read -r nodes ranks threads n steps <<< "$spec"
    hosts=pg5
    [[ $nodes == 1 ]] || hosts=pg5,pg6
    job=$(sbatch --parsable --partition=high --exclusive --mem=12G --time=00:05:00 \
        --nodes="$nodes" --nodelist="$hosts" --ntasks="$ranks" \
        --ntasks-per-node="$(((ranks+nodes-1)/nodes))" --cpus-per-task="$threads" \
        --hint=nomultithread --distribution=block:block --job-name="wave-preflight-${nodes}n-${ranks}x${threads}" \
        --output=logs/pilot.%j.out --error=logs/pilot.%j.err job.sh pilot \
        "$nodes" "$ranks" "$threads" "${ranks}x1x1" "$n" "$steps")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    printf '%sx%s\t%s\t%s\n' "$ranks" "$threads" "$nodes" "$job" >&3
    printf '%sx%s\t%s\t%s\n' "$ranks" "$threads" "$nodes" "$job"
done
