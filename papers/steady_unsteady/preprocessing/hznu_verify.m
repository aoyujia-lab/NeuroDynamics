function hznu_verify(C)
% Optional audit only. No archived regression results feed the BOLD model.
ref=fullfile(C.data,'Results','HZNU_physio_20261216');
t=readtable(fullfile(C.out,'qc.csv'));
b=readtable(fullfile(ref,'qc.csv'));
assert(isequal(t(:,1:3),b(:,1:3)));
t=t(strcmp(t.status,'ok'),:);
err=zeros(height(t),3);
fields={'physio_design','roisignals_GSR','roisignals_noGSR'};
for k=1:height(t)
    rel=fullfile('HZNU',sprintf('sub-Subject%02d',t.id(k)),sprintf('ses-%d',1+t.run(k)),'roisignals.mat');
    file=fullfile(ref,'complete',rel);
    if ~isfile(file), file=fullfile(ref,'other',rel); end
    A=load(fullfile(C.out,'scans',rel),fields{:}); B=load(file,fields{:});
    for j=1:3
        err(k,j)=max(abs(A.(fields{j})-B.(fields{j})),[],'all');
    end
end
writetable([t(:,1:2),array2table(err,'VariableNames',fields)],fullfile(C.out,'max_abs_error.csv'));
fprintf('Maximum absolute errors (%d scans): %.3g design, %.3g GSR, %.3g noGSR\n',height(t),max(err));
assert(all(err<1e-7,'all'));
T=readtable(fullfile(C.out,'controls','statistics.csv'),'TextType','string');
folder=fullfile(ref,'S15C_task_only');
P=readtable(fullfile(folder,'PSD_0172_statistics.csv'),'TextType','string');
F=readtable(fullfile(folder,'FD_combined','FD_tests.csv'),'TextType','string');
for j=1:height(T)
    if T.family(j)=="physiology"
        R=P(P.run==T.run(j)&P.signal==T.signal(j),:);
        v=R{:,{'n','rest','task','difference','low95','high95','p','q'}};
    else
        R=F(F.run==T.run(j)&F.site==T.signal(j)&F.method==T.method(j),:);
        v=R{:,{'n','rest','task','delta','low','high','p','q'}};
    end
    a=T{j,{'n','rest','task','difference','low95','high95','p','q'}};
    assert(isequal(size(v),size(a)) && all(abs(a-v)<1e-8*max(1,abs(v))),'Mismatch %s %s run %d',T.signal(j),T.method(j),T.run(j));
end
fprintf('%d control comparisons verified. See pairs.csv for FD provenance.\n',height(T));
for mode=["GSR","noGSR","Welch","Spike"]
    rel=fullfile(mode,'figure2_raw_and_ple','frequency_supplement','replication_wholebrain_statistics_joint_FDR.tsv');
    if ~isfile(fullfile(C.out,rel)), continue; end
    current=readtable(fullfile(C.out,rel),'FileType','text','Delimiter','\t');
    old=readtable(fullfile(ref,rel),'FileType','text','Delimiter','\t');
    assert(isequal(current(:,{'Analysis','Metric','nSubjects'}),old(:,{'Analysis','Metric','nSubjects'})));
    delta=max(abs(current.TaskMinusRest-old.TaskMinusRest));
    assert(delta<1e-8);
    fprintf('%s: %d effects checked, maximum absolute difference %.3g\n',mode,height(current),delta);
end
end
