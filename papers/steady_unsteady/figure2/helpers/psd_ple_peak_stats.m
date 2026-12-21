function stats = psd_ple_peak_stats(out, varargin)
% Fit PSD = background * (f / f_ref)^(-PLE) in linear PSD units.
% out(k) contains one bin's frequency, whole-brain power (subject x condition)
% and ROI power (parcel x subject x condition). A 2-D ROI input is one parcel.
% FitRange and FitExcludeRange set the fitted frequencies. Peak windows are
% always excluded and use PeakBounds or the nearest bin plus one on each side.
% Empty LowRange or HighRange omits that target from testing.
% Outcomes include background, exponent, and observed, fitted and residual
% band measures. Band deviation integrates observed minus fitted PSD.
% The paired contrast is stored as the first condition minus the second.

%% Default frequency windows
FIT_RANGE = [0.01 0.25];
LOW_RANGE = [0.01 0.04];
HIGH_RANGE = [0.0625 0.25];
PEAK_FREQ = [1/12 1/8];
PEAK_HALF_WIDTH_BINS = 1;

%% Options
p = inputParser;
addParameter(p, 'SessionNames', {}, ...
    @(x) iscell(x) || isstring(x));
addParameter(p, 'NPerm', 10000, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 100);
addParameter(p, 'AllowOverlap', false, ...
    @(x) islogical(x) && isscalar(x));
addParameter(p, 'TotalPowerBrain', [], @isnumeric);
addParameter(p, 'TotalPowerROI', [], @isnumeric);
addParameter(p, 'Alpha', 0.05, ...
    @(x) isnumeric(x) && isscalar(x) && x > 0 && x < 1);
addParameter(p, 'Seed', 1, ...
    @(x) isnumeric(x) && isscalar(x));
addParameter(p, 'FitRange', FIT_RANGE);
addParameter(p, 'LowRange', LOW_RANGE);
addParameter(p, 'HighRange', HIGH_RANGE);
addParameter(p, 'PeakFrequency', PEAK_FREQ);
addParameter(p, 'PeakBounds', []);
addParameter(p, 'FitExcludeRange', []);
addParameter(p, 'LowLabel', '');
parse(p,varargin{:});
session_names    = p.Results.SessionNames;
nPerm            = p.Results.NPerm;
allow_overlap    = p.Results.AllowOverlap;
total_brain      = p.Results.TotalPowerBrain;
total_roi        = p.Results.TotalPowerROI;
FIT_RANGE        = p.Results.FitRange;
LOW_RANGE        = p.Results.LowRange;
HIGH_RANGE       = p.Results.HighRange;
PEAK_FREQ        = p.Results.PeakFrequency(:)';
PEAK_BOUNDS      = p.Results.PeakBounds;
FIT_EXCLUDE      = p.Results.FitExcludeRange;
LOW_LABEL        = p.Results.LowLabel;
PEAK_LABEL       = arrayfun(@(f) sprintf('%.3f_Hz', f), PEAK_FREQ, 'UniformOutput', false);
rng(p.Results.Seed);

%% Input checks
nFreq = numel(out);
freq = nan(nFreq,1);

for ifreq = 1:nFreq
    assert( ...
        isnumeric(out(ifreq).freq) && ...
        isscalar(out(ifreq).freq) && ...
        isfinite(out(ifreq).freq) && ...
        out(ifreq).freq > 0, ...
        'out(%d).freq must be a positive scalar frequency.', ...
        ifreq);
    freq(ifreq) = out(ifreq).freq;
end

%% Sort frequencies
[freq,order] = sort(freq);
out = out(order);

if numel(unique(freq)) < numel(freq)
    warning( ...
        ['Duplicate frequency values detected. ', ...
         'PLE fitting is intended for one entry per spectral bin.']);
end

%% Dimensions
pb = out(1).power_brain;
pr = out(1).power_roi;
[nSubj,nSes] = size(pb);
assert(nSes >= 2, ...
    'At least two sessions/conditions are required.');

if ismatrix(pr)
    assert(isequal(size(pr),[nSubj nSes]), ...
        '2D power_roi must be [nSubj x nSes].');
    nROI = 1;
elseif ndims(pr) == 3
    [nROI,nSubj_roi,nSes_roi] = size(pr);
    assert( ...
        nSubj_roi == nSubj && ...
        nSes_roi == nSes, ...
        'power_roi dimensions do not match power_brain.');
else
    error( ...
        ['power_roi must be [nROI x nSubj x nSes] ', ...
         'or [nSubj x nSes].']);
end

%% Session labels / condition pairs

if isempty(session_names)
    session_names = arrayfun( ...
        @(x) sprintf('S%d',x), ...
        1:nSes, ...
        'UniformOutput',false);
else
    session_names = cellstr(session_names);
    assert(numel(session_names)==nSes, ...
        'SessionNames must contain nSes labels.');
end
pairs = nchoosek(1:nSes,2);
nPair = size(pairs,1);
pair_names = cell(nPair,1);

for ip = 1:nPair
    pair_names{ip} = sprintf( ...
        '%s_minus_%s', ...
        session_names{pairs(ip,1)}, ...
        session_names{pairs(ip,2)});
end

%% Optional overlap check

if isfield(out,'idx')
    idx_cell = cell(nFreq,1);
    can_check = true;
    for ifreq = 1:nFreq
        if isempty(out(ifreq).idx)
            can_check = false;
            break
        end
        if islogical(out(ifreq).idx)
            idx_cell{ifreq} = ...
                find(out(ifreq).idx);
        else
            idx_cell{ifreq} = ...
                out(ifreq).idx(:);
        end
    end
    if can_check
        for a = 1:nFreq-1
            for b = a+1:nFreq
                overlap = ...
                    intersect( ...
                        idx_cell{a}, ...
                        idx_cell{b});
                if ~isempty(overlap)
                    msg = sprintf( ...
                        ['Spectral entries at %.6f and %.6f Hz overlap. ', ...
                         'PLE fitting is intended for non-overlapping ', ...
                         'frequency bins.'], ...
                        freq(a),freq(b));
                    if allow_overlap
                        warning('%s',msg);
                    else
                        error('%s',msg);
                    end
                end
            end
        end
    end
end

%% Assemble arrays
%
% Pbrain:
%   Subject x Session x Frequency
%
% Proi:
%   ROI x Subject x Session x Frequency
Pbrain = nan(nSubj,nSes,nFreq);
Proi = nan(nROI,nSubj,nSes,nFreq);

for ifreq = 1:nFreq
    %% brain
    x = out(ifreq).power_brain;
    assert( ...
        isequal(size(x),[nSubj nSes]), ...
        'power_brain dimensions differ across frequencies.');
    Pbrain(:,:,ifreq) = ...
        x;
    %% ROI
    x = out(ifreq).power_roi;
    if ismatrix(x)
        assert( ...
            nROI==1 && ...
            isequal(size(x),[nSubj nSes]), ...
            'Inconsistent single-ROI dimensions.');
        x = ...
            reshape( ...
                x, ...
                [1 nSubj nSes]);
    else
        assert( ...
            isequal(size(x),[nROI nSubj nSes]), ...
            'power_roi dimensions differ across frequencies.');
    end
    Proi(:,:,:,ifreq) = ...
        x;
end

%% Check PSD values
v = Pbrain(isfinite(Pbrain));
assert(all(v>0), ...
    'All finite brain PSD values must be > 0.');
v = Proi(isfinite(Proi));
assert(all(v>0), ...
    'All finite ROI PSD values must be > 0.');

%% Fit-frequency mask
fit_mask = ...
    freq >= FIT_RANGE(1) & ...
    freq <= FIT_RANGE(2);
assert(sum(fit_mask)>=5, ...
    'Too few frequencies fall inside the requested fit range.');

%% Task-frequency peak masks
nPeak = numel(PEAK_FREQ);
peak_mask = false(nFreq,nPeak);
peak_center_idx = nan(nPeak,1);

for k = 1:nPeak
    [~,ic] = ...
        min( ...
            abs(freq-PEAK_FREQ(k)));
    peak_center_idx(k) = ...
        ic;
    lo = ...
        max( ...
            1, ...
            ic-PEAK_HALF_WIDTH_BINS);
    hi = ...
        min( ...
            nFreq, ...
            ic+PEAK_HALF_WIDTH_BINS);
    if isempty(PEAK_BOUNDS)
        peak_mask(lo:hi,k) = true;
    else
        peak_mask(:,k) = freq >= PEAK_BOUNDS(k,1) & freq <= PEAK_BOUNDS(k,2);
    end
end
all_peak_mask = any(peak_mask,2);

%% PRIMARY scale-free background mask
%
% Task peak windows are always excluded. FitExcludeRange optionally removes
% the intrinsic band as well, while its deviation is still evaluated.
background_mask = ...
    fit_mask & ...
    ~all_peak_mask;
reference_mask = background_mask; % Keep the reference fixed across fit sensitivities.
for irange = 1:size(FIT_EXCLUDE,1)
    excluded = freq>=FIT_EXCLUDE(irange,1) & freq<=FIT_EXCLUDE(irange,2);
    background_mask(excluded) = false;
end
assert(sum(background_mask)>=5, ...
    ['Too few frequency bins remain after exclusion ', ...
     'of the two task-frequency peaks.']);

%% Target masks

%% Target 1: 0.01-0.04 Hz

% Empty ranges skip the corresponding band statistics for replication datasets.
low_mask = false(size(freq));
target = struct('label',{},'mask',{},'range',{});
if ~isempty(LOW_RANGE)
    low_mask = freq >= LOW_RANGE(1) & freq <= LOW_RANGE(2);
    label = LOW_LABEL;
    if isempty(label), label = sprintf('%g-%g_Hz',LOW_RANGE); end
    target(end+1) = struct('label',label, ...
        'mask',low_mask,'range',LOW_RANGE);
end
for k = 1:nPeak
    target(end+1) = struct('label',PEAK_LABEL{k},'mask',peak_mask(:,k), ...
        'range',[min(freq(peak_mask(:,k))) max(freq(peak_mask(:,k)))]);
end
if ~isempty(HIGH_RANGE)
    high_mask = freq >= HIGH_RANGE(1) & freq <= HIGH_RANGE(2);
    target(end+1) = struct('label',sprintf('%g-%g_Hz',HIGH_RANGE), ...
        'mask',high_mask,'range',HIGH_RANGE);
end
nTarget = numel(target);

%% Reference frequency
%
% Center the log-frequency axis at the geometric mean of the background
% fitting bins.
logf = log(freq);
logf_ref = ...
    mean( ...
        logf(reference_mask));
f_ref = exp(logf_ref);
xlogf = logf-logf_ref;

%% Metadata
stats = struct;
stats.meta.nSubj = nSubj;
stats.meta.nSes = nSes;
stats.meta.nFreq = nFreq;
stats.meta.nROI = nROI;
stats.meta.nPerm = nPerm;
stats.meta.session_names = session_names;
stats.meta.pairs = pairs;
stats.meta.pair_names = pair_names;
stats.meta.freq = freq;
stats.meta.fit_range = FIT_RANGE;
stats.meta.low_range = LOW_RANGE;
stats.meta.high_range = HIGH_RANGE;
stats.meta.background_mask = background_mask;
stats.meta.background_includes_low_band = any(background_mask & low_mask);
stats.meta.fit_exclude_range = FIT_EXCLUDE;
stats.meta.reference_mask = reference_mask;
stats.meta.peak_requested = PEAK_FREQ;
stats.meta.peak_actual = freq(peak_center_idx);
stats.meta.peak_mask = peak_mask;
stats.meta.peak_half_width_bins = PEAK_HALF_WIDTH_BINS;
stats.meta.peak_bounds_requested = PEAK_BOUNDS;
stats.meta.low_band_overlaps_peak = any(low_mask & all_peak_mask);
stats.meta.reference_frequency = f_ref;
stats.meta.model = 'PSD = background * (f / f_ref)^(-PLE) + deviation';
stats.meta.power_scale = 'linear_psd';
stats.meta.primary_fit = sprintf( ...
    '%g-%g Hz; task peak windows and FitExcludeRange removed from the fit.', FIT_RANGE);
stats.meta.primary_inference = ...
    'Participant bootstrap CIs and two-sided paired sign-flip tests.';

for it = 1:nTarget
    stats.meta.target(it).label = ...
        target(it).label;
    stats.meta.target(it).range = ...
        target(it).range;
    stats.meta.target(it).mask = ...
        target(it).mask;
end

%% Fit participant spectra and integrate observed, fitted and residual power.
df = median(diff(freq));
assert(all(abs(diff(freq)-df)<1e-9),'Integrated power needs a uniform frequency grid.');
band_masks = [target.mask];
stats.brain = summarize_spectra(Pbrain,[nSubj nSes],xlogf,background_mask,band_masks,df);
stats.roi = summarize_spectra(Proi,[nROI nSubj nSes],xlogf,background_mask,band_masks,df);
stats.meta.seed = p.Results.Seed;
stats = resample_psd_statistics(stats);
if ~isempty(total_brain) || ~isempty(total_roi)
    error('Total variance is analyzed separately with paired_resampling.');
end
end

function S = summarize_spectra(power,dims,x,fit_mask,bands,df)
nFreq = numel(x);
power = reshape(power,[],nFreq)';
[fitted,A,chi,r2] = fit_linear_power_law(power,x,fit_mask);
S.subject.background_level = reshape(A,dims);
S.subject.ple = reshape(chi,dims);
S.fit_r2 = reshape(r2,dims);
nb = size(bands,2);
observed = nan(size(power,2),nb);
expected = observed;
for b = 1:nb
    raw = power(bands(:,b),:);
    prediction = fitted(bands(:,b),:);
    prediction(~isfinite(raw)) = NaN;
    observed(:,b) = sum(raw,1,'omitnan')'*df;
    expected(:,b) = sum(prediction,1,'omitnan')'*df;
    missing = ~any(isfinite(raw),1) | ~isfinite(A);
    observed(missing,b) = NaN;
    expected(missing,b) = NaN;
end
S.subject.absolute = reshape(observed,[dims nb]);
S.subject.expected_sf = reshape(expected,[dims nb]);
S.subject.deviation = reshape(observed-expected,[dims nb]);
end
