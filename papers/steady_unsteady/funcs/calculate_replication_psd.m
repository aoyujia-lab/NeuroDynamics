function [psd_raw, freq, subjects, scan_lengths, matched_brain, matched_starts, run_brain, matched_run_brain] = calculate_replication_psd(R, matched_only)
% Absolute PSD density on one grid; matched segments are paired within subject.
if nargin<2, matched_only=false; end
if ~isfield(R,'method'), R.method="periodogram"; end
window=52;
if strcmp(R.name,'HZNU'), window=140; end
subjects = dir(fullfile(R.data_dir, 'sub*'));
subjects = subjects([subjects.isdir]);
nSubj = numel(subjects);
fs = 1/R.TR;
f = (0:R.nfft/2)' * fs/R.nfft;
% Omit the final two bins for ZJU and four for HZNU.
keep = find(f >= R.fit_range(1) & f <= R.fit_range(2));
freq = f(keep);
nSession = numel(R.sessions);
nWindow = numel(R.matched_names);
psd_raw = [];
run_brain = [];
if ~matched_only
    psd_raw = zeros(numel(freq), R.nROI, nSubj, 2);
    run_brain = nan(numel(freq), nSubj, nSession);
end
scan_lengths = zeros(nSubj, nSession);
matched_run_brain = nan(numel(freq), nSubj, nSession, nWindow);
matched_starts = zeros(nSubj, nSession, nWindow);

for isub = 1:nSubj
    fprintf('%s PSD: subject %d/%d\n', R.name, isub, nSubj);
    signals = cell(1,nSession);
    for ic = 1:nSession
        file = fullfile(R.data_dir, subjects(isub).name, R.sessions{ic}, 'roisignals.mat');
        S = load(file, R.signal_field, 'PSC');
        assert(isfield(S,'PSC') && strcmp(S.PSC.signal_units,'%BOLD'), 'Expected PSC ROI data: %s', file);
        signals{ic} = double(S.(R.signal_field));
        scan_lengths(isub,ic) = size(signals{ic},2);
        if ~matched_only
            x=signals{ic}';
            confounds=[];
            if R.method=="Spike"
                confounds=spike_confounds(R.name,subjects(isub).name,R.sessions{ic},size(x,1));
            elseif R.linear_detrend
                x=detrend(x,1);
            end
            p=scan_psd(x,fs,R.nfft,R.method,window,confounds);
            density = p(keep,:);
            run_brain(:,isub,ic) = mean(density,2);
            if ic == 1
                psd_raw(:,:,isub,1) = density;
            else
                % Equal weight for every Task run within this participant.
                psd_raw(:,:,isub,2) = psd_raw(:,:,isub,2) + density/(nSession-1);
            end
        end
    end
    nMatched = min(scan_lengths(isub,:));
    for ic = 1:nSession
        for iw = 1:nWindow
            switch R.matched_names{iw}
                case 'First',  start = 1;
                case 'Middle', start = floor((scan_lengths(isub,ic)-nMatched)/2)+1;
                case 'Last',   start = scan_lengths(isub,ic)-nMatched+1;
            end
            matched_starts(isub,ic,iw) = start;
            segment = signals{ic}(:, start:start+nMatched-1);
            p = spectrum(segment', R, fs);
            matched_run_brain(:,isub,ic,iw) = mean(p(keep,:),2);
        end
    end
end
if nWindow==0, matched_brain=[]; return; end
matched_brain = cat(3, matched_run_brain(:,:,1,:), mean(matched_run_brain(:,:,2:end,:),3));
end

function p = spectrum(signal, R, fs)
assert(size(signal,1) <= R.nfft, 'NFFT is shorter than the scan in %s.', R.name);
if isfield(R,'linear_detrend') && R.linear_detrend
    signal = detrend(signal,1);
end
p = periodogram(signal, [], R.nfft, fs);
end
