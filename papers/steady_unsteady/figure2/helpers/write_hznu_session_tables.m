function S = write_hznu_session_tables(R,folder,which)
% Each Task run has its own paired Rest comparison. Correct across the six runs.
if nargin<3, which='both'; end
metrics = {'Raw power','PLE background','PLE exponent','Peak deviation'};
windows = [{'Full'}, R.config.matched_names];
nRun = size(R.session_stats,1);
nWindow = numel(windows);
nMetric = numel(metrics);
selected_windows = 1:nWindow;
if strcmp(which,'full'), selected_windows = 1; end
if strcmp(which,'matched'), selected_windows = 2:nWindow; end
estimate = nan(nRun,nWindow,nMetric);
limits = nan(nRun,nWindow,nMetric,2);
t = estimate; df = estimate;
p = estimate;
d = estimate;
for r = 1:nRun
    for w = selected_windows
        S = R.session_stats{r,w}.brain;
        tests = {S.band.absolute.pair,S.background_level.pair,S.ple.pair,S.band.deviation.pair};
        values = {S.subject.absolute,S.subject.background_level,S.subject.ple,S.subject.deviation};
        for m = 1:nMetric
            a = tests{m};
            estimate(r,w,m) = -a.estimate;
            limits(r,w,m,:) = reshape(-flip(a.ci(:)),1,1,1,2);
            t(r,w,m) = -a.t; df(r,w,m) = a.df;
            p(r,w,m) = a.p_perm;
            delta = values{m}(:,2)-values{m}(:,1);
            d(r,w,m) = mean(delta)/std(delta);
        end
    end
end

q = p;
for family = {1, 2:nWindow}
    w = intersect(selected_windows,family{1});
    if isempty(w), continue; end
    q(:,w,1) = spm_P_FDR(p(:,w,1));
    q(:,w,2:4) = spm_P_FDR(p(:,w,2:4));
end

rows = {};
run_labels = cell(nRun,1);
for r = 1:nRun
    session = R.config.sessions{r+1};
    use = R.session_eligible(:,r);
    run_labels{r} = sprintf('Run %d (%s)',r,session);
    for w = selected_windows
        lengths = R.scan_lengths(use,[1 r+1]);
        if w>1, lengths = [R.matched_length(use) R.matched_length(use)]; end
        for m = 1:nMetric
            rows(end+1,:) = {r,session,windows{w},metrics{m},nnz(use), ...
                min(lengths(:,1)),max(lengths(:,1)),min(lengths(:,2)),max(lengths(:,2)), ...
                estimate(r,w,m),limits(r,w,m,1),limits(r,w,m,2),t(r,w,m),p(r,w,m),q(r,w,m), ...
                d(r,w,m),R.config.nfft,df(r,w,m)};
        end
    end
end
T = cell2table(rows,'VariableNames',{'TaskRun','TaskSession','Analysis','Metric','nSubjects', ...
    'Rest_N_min','Rest_N_max','Task_N_min','Task_N_max', ...
    'TaskMinusRest','CI_low','CI_high','LMM_t','p_permutation','q_permutation', ...
    'Cohen_dz','NFFT','LMM_df'});
if ~isfolder(folder), mkdir(folder); end
writetable(T,fullfile(folder,'HZNU_task_sessions_statistics.tsv'),'FileType','text','Delimiter','\t');

S = struct('windows',{windows},'metrics',{metrics},'nRun',nRun,'nMetric',nMetric, ...
    'nWindow',nWindow,'selected_windows',selected_windows,'estimate',estimate,'q',q,'run_labels',{run_labels});
end
