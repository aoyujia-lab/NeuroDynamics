function [Q,S] = figure7_main(options)
% Summarize the 20-seed whole-brain simulations and render independent panels.
% Section="spatial" compares the fixed-gain simulation with participant maps.
arguments
    options.RoiRoot (1,1) string = ""
    options.OutputDirectory (1,1) string = ""
    options.JointResults (1,1) string = ""
    options.ControlResults (1,1) string = ""
    options.Plot (1,1) logical = true
    options.Section (1,1) string {mustBeMember(options.Section,["main","supplement","all","spatial"])} = "main"
end
%% Setup
paper = fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
if options.Section == "spatial"
    Q = figure7_spatial_agreement(JointResults=options.JointResults, ...
        RoiRoot=options.RoiRoot,OutputDirectory=options.OutputDirectory);
    S = struct();
    return
end
P = project_paths();

%% Analysis
[Q,stats_dir,panel_dir] = analyse_joint_workstation(P,options.JointResults);
S = struct();
if options.Section ~= "main"
    control = options.ControlResults;
    if control == ""
        name = 'simulation_results_sc_default_0p25';
        candidates = {fullfile(P.data.root,'simulation',name,'full'), ...
            fullfile(P.results.root,name,'full'), ...
            fullfile(paper,'figure7','network','results',name,'full')};
        control = candidates{1};
        for k = 1:numel(candidates)
            if isfile(fullfile(candidates{k},'figure6_summary.mat')) || ...
                    isfile(fullfile(candidates{k},'figure6_simulation_results.mat'))
                control = candidates{k};
                break
            end
        end
    end
    S = analyse_sc_controls(control,stats_dir);
end

%% Visualization
if options.Plot
    draw_figure7(Q,S,panel_dir,options.Section);
end
end

function [Q,stats_dir,panel_dir] = analyse_joint_workstation(P,source)
% Summarize the latest workstation's matched gain/intensity simulations.
name = 'figure6_joint_intensity_results.mat';
if source == "", source=joint_simulation_file(P); end
file = source;
if isfolder(source), file = fullfile(source,name); end
D = load(file,'C','F','SC','J','plan','frequency','status','selected');
assert(D.C.jr.stim==.25 && isequal(D.plan.input_levels(:),(0:10)'/20), ...
    'Use the Figure 7 joint simulation with reference amplitude 0.25 and the 0–0.5 grid.');
assert(numel(D.F.seeds)==20 && numel(D.selected)==height(D.J) && all(D.status>0,'all'), ...
    'Complete the 20-seed full joint simulation first.');
stats_dir = fullfile(P.results.figure_data,'Figure7','Supplement','SC_controls');
panel_dir = fullfile(P.results.panels,'Figure7');
intersection = D.SC.input_ids{1};
groups = {intersection,setdiff(1:numel(D.SC.group),intersection)};
regions = ["Input (VIS/SMN)","Other regions"];
n = numel(D.F.seeds);
nJob = height(D.J);
f = D.frequency(:);
df = D.C.data.FS/D.F.nfft;
low = f>=round(.01/df)*df & f<=round(.04/df)*df;
power = nan(nJob,n,3,2);
archive = matfile(file);
gains = [D.C.jr.alpha D.C.jr.beta D.C.jr.r0];
is_reference = all(abs(D.J{:,{'Alpha','Beta','R0'}}-gains)<1e-12,2);
reference_jobs = find(is_reference & ((D.J.Protocol==1 & D.J.InputAmplitude==0) | ...
    (D.J.Protocol>1 & abs(D.J.InputAmplitude-D.C.jr.stim)<1e-12)));
[~,order] = sort(D.J.Protocol(reference_jobs));
reference_jobs = reference_jobs(order);
assert(isequal(D.J.Protocol(reference_jobs),[1;2;3]),'Missing reference spectra.');
spectra = nan(numel(f),n,3,2);
coherence = spectra;
have_seed_files = all(isfile(fullfile(fileparts(file),compose("seed_%03d.mat",D.F.seeds))));
for seed = 1:n
    target = archive.power_roi(:,:,:,seed);
    psd = archive.network_psd(:,:,:,seed);
    valid = D.status(:,seed)==1;
    for r = 1:2
        counts = accumarray(D.SC.group(groups{r}),1,[numel(D.F.networks) 1]);
        use = counts>0;
        total = accumarray(D.SC.group(:),1,[numel(D.F.networks) 1]);
        assert(all(counts(use)==total(use)),'Network-level PSD cannot reconstruct a partial network.');
        density = reshape(sum(psd(low,use,:).*reshape(counts(use),1,[],1),[1 2]),[],1);
        power(:,seed,1,r) = density*df/numel(groups{r});
        power(:,seed,2:3,r) = permute(mean(target(:,groups{r},:),2),[3 2 1]);
        power(~valid,seed,:,r) = NaN;
        weighted_psd = sum(psd(:,use,reference_jobs).*reshape(counts(use),1,[],1),2)/numel(groups{r});
        spectra(:,seed,:,r) = weighted_psd;
        spectra(:,seed,~valid(reference_jobs),r) = NaN;
    end
    if have_seed_files
        seed_file = matfile(fullfile(fileparts(file),sprintf('seed_%03d.mat',D.F.seeds(seed))));
        assert(isequal(reshape(seed_file.selected,[],1),D.selected(:)), 'Figure 7 seed job order differs from the summary.');
        all_curves = seed_file.class_coherence;
        curves = all_curves(:,:,reference_jobs);
        coherence(:,seed,:,:) = permute(curves,[1 4 3 2]);
        coherence(:,seed,~valid(reference_jobs),:) = NaN;
    end
end
Q.frequency = f;
Q.spectra = seed_summary(spectra);
Q.coherence = struct();
if have_seed_files, Q.coherence = seed_summary(coherence); end
Q.delta = seed_summary(power-power(D.plan.baseline,:,:,:));
Q.power = seed_summary(power);
Q.jobs = D.J;
Q.plan = D.plan;
Q.regions = regions;
Q.bands = ["0.01–0.04 Hz","0.083 Hz","0.125 Hz"];
Q.reference = [D.C.jr.alpha D.C.jr.beta D.C.jr.r0];
Q.amplitude = D.C.jr.stim;

[job,band,region] = ndgrid(1:nJob,Q.bands,regions);
T = [D.J(job(:),:) table(job(:),band(:),region(:),Q.power.mean(:),Q.delta.mean(:), ...
    Q.delta.low(:),Q.delta.high(:),Q.delta.n(:), ...
    'VariableNames',{'Job','Band','Region','MeanPower','RestPairedDifference','CI95_Low','CI95_High','ValidSeeds'})];
main = fullfile(P.results.figure_data,'Figure7','Main');
if ~isfolder(main), mkdir(main); end
writetable(T,fullfile(main,'joint_power_statistics.tsv'),'FileType','text','Delimiter','\t');
write_reference_curves(Q.spectra,f,regions,fullfile(main,'reference_PSD.tsv'));
if have_seed_files
    folder = fullfile(P.results.figure_data,'Figure7','Supplement','Reference_coherence');
    if ~isfolder(folder), mkdir(folder); end
    write_reference_curves(Q.coherence,f,regions,fullfile(folder,'reference_coherence.tsv'));
end
end

function write_reference_curves(S,f,regions,file)
[frequency,condition,region] = ndgrid(f,["Rest","Steady","Unsteady"],regions);
T = table(frequency(:),condition(:),region(:),S.mean(:),S.low(:),S.high(:),S.n(:), ...
    'VariableNames',{'Frequency_Hz','Condition','Region','Mean','CI95_Low','CI95_High','ValidSeeds'});
writetable(T,file,'FileType','text','Delimiter','\t');
end

function S = analyse_sc_controls(source,stats_dir)
% Summarize the empirical, SC-zero and strength-matched shuffled SC controls.
file = source;
if isfolder(source)
    file = fullfile(source,'figure6_summary.mat');
    if ~isfile(file), file = fullfile(source,'figure6_simulation_results.mat'); end
end
if ~isfolder(stats_dir), mkdir(stats_dir); end
D = load(file,'R'); R = D.R;
assert(R.all_complete && R.C.jr.stim==.25 && isequal(R.D.width(2:3),[1 1]) && ...
    R.D.right_unsteady_shift==0 && strcmp(R.F.run_mode,'full'), ...
    'Use the completed SC controls with 1 s pulses, recorded onsets and amplitude 0.25.');
ref = [R.C.jr.alpha R.C.jr.beta R.C.jr.r0];
use = all(abs(R.J{:,{'Alpha','Beta','R0'}}-ref)<1e-12,2) & R.J.InputSet==1 & ...
    abs(R.J.InputAmplitude-R.C.jr.stim)<1e-12 & R.J.Protocol>1;
jobs = find(use);
assert(numel(jobs)==6,'The controls require both tasks across the three SC settings.');
S.stats = seed_summary(R.class_power(jobs,:,:,:)-R.class_power(R.plan.baseline(jobs),:,:,:));
S.jobs = R.J(jobs,:);
S.bands = ["0.083 Hz","0.125 Hz"];
S.regions = ["Input (VIS/SMN)","Other regions"];
S.controls = string(R.F.sc_names);
[j,b,r] = ndgrid(1:numel(jobs),S.bands,S.regions);
T = [S.jobs(j(:),:) table(b(:),r(:),S.stats.mean(:),S.stats.low(:),S.stats.high(:),S.stats.n(:), ...
    'VariableNames',{'Band','Region','RestPairedDifference','CI95_Low','CI95_High','ValidSeeds'})];
writetable(T,fullfile(stats_dir,'SC_control_statistics.tsv'),'FileType','text','Delimiter','\t');
if isfield(R,'class_coherence')
    S.coherence = seed_summary(R.class_coherence(jobs,:,:,:)-R.class_coherence(R.plan.baseline(jobs),:,:,:));
    L = S.coherence;
    T = [S.jobs(j(:),:) table(b(:),r(:),L.mean(:),L.low(:),L.high(:),L.n(:), ...
        'VariableNames',{'Band','Region','RestPairedDifference','CI95_Low','CI95_High','ValidSeeds'})];
    writetable(T,fullfile(stats_dir,'SC_control_coherence_statistics.tsv'),'FileType','text','Delimiter','\t');
end
end

function S = seed_summary(X)
n = sum(isfinite(X),2);
df = max(n-1,1);
critical = sqrt(df.*(1./betaincinv(.05,df/2,.5)-1));
half = critical.*std(X,0,2,'omitnan')./sqrt(n);
half(n<2) = NaN;
S.mean = squeeze(mean(X,2,'omitnan'));
S.low = squeeze(mean(X,2,'omitnan')-half);
S.high = squeeze(mean(X,2,'omitnan')+half);
S.n = squeeze(n);
end
