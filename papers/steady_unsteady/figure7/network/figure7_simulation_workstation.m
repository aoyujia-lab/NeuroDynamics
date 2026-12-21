clear; clc;

%% Setup: workstation simulation only
folder = fileparts(mfilename('fullpath'));
addpath(fullfile(folder, 'funcs'));

F.run_mode = 'full';               % Use smoke mode for a four-configuration smoke test.
F.n_workers = 4;                   % Parallelize configurations within each seed. Use 0 for serial execution.
F.seeds = 1:20;

% Keep the input files beside this script.
F.sc_file = fullfile(folder, 'averageConnectivity_Fpt.mat');
F.event_file = fullfile(folder, 'unsteady_events.csv');
F.atlas_file = fullfile(folder, 'Glasser360_CABNP_networks.tsv');
F.output_root = fullfile(folder, 'results', 'simulation_results_sc_default_0p25');
joint_results = '';                % Optional full directory from the joint-intensity run.

%% PSD, coherence and stimulus settings
F.nfft = 512;
F.frequency_limits = [.009765625 .25];
F.target_frequencies = [1/12 1/8];
F.welch_window = 116;
F.welch_overlap = 58;
F.drop_TR = 10;
F.balloon_trim_sec = 60;
F.steady_pulse_width = 1;
F.unsteady_pulse_width = 1;
F.right_unsteady_shift = 0;
F.sc_null_seed = 7300;
F.strength_tolerance = 1e-8;
F.strength_iterations = 5000;
F.networks = {'VIS', 'SMN', 'CON', 'DAN', 'LAN', 'FPN', 'AUD', 'DMN', 'MMN', 'ORA'};
F.protocols = {'Rest', 'Steady', 'Unsteady'};
F.sc_names = {'Empirical', 'SC zero', 'Strength-matched shuffled'};
F.balloon = struct('taus', .65, 'tauf', .41, 'tauo', .98, 'nu', 40.3, 'r0', 25, ...
    'alpha', .32, 'epsilon', .5, 'E0', .4, 'TE', .04, 'V0', .04);

%% Jansen-Rit parameters: same as params_main
C.data.TR = 2;
C.data.FS = 1 / C.data.TR;
C.data.nTR = 290;
C.data.nROI = 360;
C.data.excludesubjects = [2 35];     % Retain the original participant exclusions for empirical validation.
C.jr.dt        = 1e-3;
C.jr.teq       = 60;
C.jr.tmax      = 660;
C.jr.downsamp  = 1;
C.jr.seed      = 1;
C.jr.verbose   = false;
C.jr.returnBurn = false;
C.jr.a_vel  = 100;
C.jr.ad_vel = 50;
C.jr.b_vel  = 50;
C.jr.p      = 2;
C.jr.sigma  = 2;
C.jr.C  = 135;
C.jr.C1 = 1;
C.jr.C2 = 0.8;
C.jr.C3 = 0.25;
C.jr.C4 = 0.25;
C.jr.A      = 3.25;
C.jr.B      = 22;
C.jr.alpha  = 0.5;
C.jr.beta  = 0.25;
C.jr.e0 = 2.5;
C.jr.v0 = 6;
C.jr.r0 = 0.56;
C.jr.r1 = 0.56;
C.jr.r2 = 0.56;
C.jr.stim = 0.25;                  % Reference input amplitude.
C.jr.G = 1;

%% Short test settings
F.smoke_seconds = 180;
F.smoke_tmax = 130;
F.smoke_burn = 2;
F.smoke_trim = 2;
F.smoke_jobs = 4;
if strcmp(F.run_mode, 'smoke')
    C.jr.teq = F.smoke_burn;
    C.jr.tmax = F.smoke_tmax;
    F.balloon_trim_sec = F.smoke_trim;
    F.drop_TR = 0;
    F.seeds = 1;
    F.n_workers = 0;
    F.welch_window = 32;
    F.welch_overlap = 16;
end

out = fullfile(F.output_root, F.run_mode);
if ~exist(out, 'dir')
    mkdir(out);
end

%% Whole-brain network model: SC and network definitions
% Align structural connectivity to Glasser/CAB-NP by parcel ID.
S = load(F.sc_file, 'Fpt', 'parcelIDs');
atlas = readtable(F.atlas_file, 'FileType', 'text', 'Delimiter', '\t');
labels = erase(string(atlas.GlasserLabel), '_ROI');
[~, order] = ismember(string(S.parcelIDs), labels);
atlas = atlas(order, :);
atlas.SCRow = (1:360)';
atlas.ParcelID = string(S.parcelIDs);

M = 10.^S.Fpt;
M(~isfinite(M)) = 0;
M(1:361:end) = 0;
M = (M + M') / 2;
SC.raw = M;
SC.weights = M ./ sum(M, 2);       % Incoming connectivity weights sum to one for each parcel.

source_networks = {'Visual1', 'Visual2', 'Somatomotor', 'Cingulo-Opercular', ...
    'Dorsal-Attention', 'Language', 'Frontoparietal', 'Auditory', 'Default', ...
    'Posterior-Multimodal', 'Ventral-Multimodal', 'Orbito-Affective'};
target_networks = {'VIS', 'VIS', 'SMN', 'CON', 'DAN', 'LAN', 'FPN', 'AUD', ...
    'DMN', 'MMN', 'MMN', 'ORA'};
SC.group = zeros(360, 1);
for i = 1:numel(source_networks)
    net = strcmp(atlas.CABNPNetwork, source_networks{i});
    SC.group(net) = find(strcmp(F.networks, target_networks{i}));
end
SC.network_names = F.networks;
atlas.Figure7Network = reshape(string(F.networks(SC.group)), [], 1);

vis_smn = find(ismember(SC.group, [1 2]));
SC.input_names = {'VIS_SMN'};
SC.input_ids = {vis_smn};
SC.input_mask = {repmat(double(ismember((1:360)', vis_smn)), 1, 2)};
atlas.Input_VIS_SMN = logical(SC.input_mask{1}(:, 1));
SC.atlas = atlas;
SC.source_file = F.sc_file;
SC.method = '10.^Fpt; zero diagonal; linear symmetrization; no threshold; row normalization';
SC.maximum_asymmetry = max(abs(M - M'), [], 'all');
SC.minimum_weight = min(M(M > 0));
SC.maximum_weight = max(M, [], 'all');
SC.degree = sum(M > 0, 2);
SC.strength = sum(M, 2);

%% Task design: Rest, Steady, Unsteady
% Present the task after neural burn-in and hemodynamic settling.
duration = C.jr.tmax - F.balloon_trim_sec;
events = readmatrix(F.event_file);
elapsed = (events(:, 1) - events(1, 1)) / 1000;
steady_onsets = {0:12:duration, 2:8:duration};
unsteady_onsets = {round(elapsed(events(:, 2) == 6), 1)', ...
    round(elapsed(events(:, 2) == 9) + F.right_unsteady_shift, 1)'};
for i = 1:2
    t = steady_onsets{i};
    steady_onsets{i} = t(t <= duration - F.steady_pulse_width);
    t = unsteady_onsets{i};
    unsteady_onsets{i} = t(t >= 0 & t <= duration - F.unsteady_pulse_width);
end
D.onsets = {{[], []}, steady_onsets, unsteady_onsets};
D.width = [F.steady_pulse_width F.steady_pulse_width F.unsteady_pulse_width];
D.duration = duration;
D.stimulus_delay = F.balloon_trim_sec;
D.event_file = F.event_file;
D.right_unsteady_shift = F.right_unsteady_shift;
D.note = 'Both stimulus streams enter all selected input parcels.';

%% Structural connectivity controls at the default gains
% Each connectivity matrix has its own zero-input Rest for the paired contrasts.
base = [C.jr.alpha C.jr.beta C.jr.r0];
[protocol, connectivity] = ndgrid(1:numel(F.protocols), 1:numel(F.sc_names));
protocol = protocol(:);
connectivity = connectivity(:);
nJob = numel(protocol);
jobs = [repmat(base, nJob, 1), C.jr.stim*(protocol > 1), protocol, connectivity, ones(nJob, 1)];
J = array2table(jobs, 'VariableNames', ...
    {'Alpha', 'Beta', 'R0', 'InputAmplitude', 'Protocol', 'SC', 'InputSet'});
rest = find(protocol == 1);
plan.baseline = rest(connectivity);
plan.default_rest = rest(1);
plan.default_steady = find(connectivity == 1 & protocol == 2);
plan.default_unsteady = find(connectivity == 1 & protocol == 3);
plan.default_disconnected = find(connectivity == 2 & protocol == 2);
plan.smoke_order = [plan.default_rest plan.default_steady ...
    plan.default_disconnected plan.default_unsteady];
plan.columns = J.Properties.VariableNames;
plan.default_controls = true;

%% Analysis: simulate BOLD, calculate absolute PSD and coherence
definition = fullfile(out, 'analysis_definition.mat');
[C, F, SC, D, J, plan, prior_unsteady] = figure7_resume_definition(definition, C, F, SC, D, J, plan);
if ~isfile(definition)
    assert(isempty(dir(fullfile(out, 'seed_*.mat'))), 'Seed files require their original analysis_definition.mat.');
    save(definition, 'C', 'F', 'SC', 'D', 'J', 'plan', '-v7.3');
end
nJob = height(J);
nROI = height(SC.atlas);
frequency = (0:F.nfft/2)' * C.data.FS / F.nfft;
keep = find(frequency >= F.frequency_limits(1) & frequency <= F.frequency_limits(2));
keep(end) = [];                    % Omit the Nyquist bin.
selected = 1:nJob;
if strcmp(F.run_mode, 'smoke')
    selected = plan.smoke_order(1:F.smoke_jobs);
end

reference = [];
if strcmp(F.run_mode, 'full')
    reference = figure7_joint_reference(folder, joint_results, C, F, SC, D, J);
end
figure7_run_seeds(out, C, F, SC, D, J, plan, frequency(keep), selected, prior_unsteady, reference);
figure7_publish_definition(definition, C, F, SC, D, J, plan, frequency(keep));

%% Summarize and export one portable result file
% Summarize the simulation results for plotting on the analysis computer.
R = figure7_summarize(out);
fprintf('Finished: %d/%d seed-jobs; invalid: %d.\n', R.n_finished, R.n_expected, R.n_invalid);
if R.all_complete
    simulation_file = fullfile(out, 'figure6_simulation_results.mat');
    done = uint8(R.status);
    power_dimensions = {'Seed', 'Band', 'ROI', 'Configuration'};
    save(simulation_file, 'R', 'done', 'power_dimensions', '-v7.3');
    final = matfile(simulation_file, 'Writable', true);
    final.power_roi(numel(F.seeds), 2, nROI, nJob) = 0;
    for iseed = 1:numel(F.seeds)
        source = matfile(fullfile(out, sprintf('seed_%03d.mat', F.seeds(iseed))));
        final.power_roi(iseed, :, :, :) = reshape(source.power_roi, 1, 2, nROI, nJob);
    end
    fprintf('Copy this file to the personal computer:\n%s\n', simulation_file);
end
