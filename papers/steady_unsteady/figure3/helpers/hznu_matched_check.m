function hznu_matched_check(out)
% Check against the independent duration-matched GSR analysis if available.
ref=fullfile(fileparts(out),'GSR','figure2_raw_and_ple','frequency_supplement', ...
    'HZNU','HZNU_task_sessions_statistics.tsv');
if ~isfile(ref), return; end
A=readtable(fullfile(out,'segments.tsv'),'FileType','text','Delimiter','\t');
R=readtable(ref,'FileType','text','Delimiter','\t','TextType','string');
R=R(R.Analysis~="Full" & R.Metric=="Raw power",{'TaskRun','Analysis','TaskMinusRest'});
assert(height(R)==18 && height(A)==360);
names=["First","Middle","Last"];
for j=1:height(R)
    use=A.Run==R.TaskRun(j) & A.Position==find(names==R.Analysis(j));
    assert(nnz(use)==20);
    R.Recomputed(j)=mean(A.PeakTask(use)-A.PeakRest(use));
end
R.Error=abs(R.Recomputed-R.TaskMinusRest);
assert(max(R.Error)<1e-10,'Matched Task - Rest failed verification.');
writetable(R,fullfile(out,'verification.tsv'),'FileType','text','Delimiter','\t');
end
