# Usage: awk -v rounds=40 -f audit.awk FILE.csv
BEGIN{FS=","}
function verify(ok,why){
    if(!ok){print "FAIL at " NR ": " why > "/dev/stderr";failed=1;exit 1}
}
NR==1{verify($1=="phase" && $15=="gpu_used","header");next}
{
    verify(NF==15,"truncated sample")
    verify($6<=$5 && $5<=$7 && $14<=$13,"logical accounting")
    if($5>peak)peak=$5
    if($6>max_commit)max_commit=$6
    if($13>reserve)reserve=$13
}
$1=="initial"{initial=$15}
$1=="weights"{weight=$12; buffers=$11;verify(weight>0,"weights")}
$1=="after_edges"{warm=$15}
$1=="empty_pool"{base=$12; verify(base==weight+$7,"unexpected allocations")}
$1~/^prefill_/ {verify($2==3 && $3==0 && $4==0,"prefill ownership");prefills++}
$1~/^drained_/ || $1=="churn_drained" {
    verify($2+$3+$4+$5+$6+$8==0,"pending resources")
    verify($7==16515072 && $9==3 && $10==3 && $11==buffers+6 && $12==base,"persistent pool baseline")
    if($1=="churn_drained"){churn++;next}
    if(!drains || $15<lo)lo=$15
    if(!drains || $15>hi)hi=$15
    drains++
}
$1=="released_0"{verify($2==2 && $3==1 && $4==1 && $8>0,"observer lifetime");pending++}
$1=="after_pool"{verify($7+$8+$9+$10==0 && $11==buffers && $12==weight,"weights-only baseline");after=$15}
$1=="final"{for(i=2;i<=12;i++)verify($i==0,"application allocation");final=$15}
END{
    if(failed)exit 1
    verify(drains==rounds && prefills==rounds && churn==1 && pending==1 && warm && after && final && $1=="final","missing phases")
    printf "PASS %s rounds=%d peak_logical=%.0f peak_committed=%.0f cuda_pool_reserved=%.0f drained_range_MiB=%.2f..%.2f warm_MiB=%.2f after_pool_MiB=%.2f initial_MiB=%.2f final_MiB=%.2f\n",FILENAME,rounds,peak,max_commit,reserve,lo/1048576,hi/1048576,warm/1048576,after/1048576,initial/1048576,final/1048576
}
