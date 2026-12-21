function H = params_hznu_hrf()
% HZNU run timing and design settings shared by Figures 3–5.

H = params_hznu();
H.fingerprint_normalization = [10 510]/1024;
H.sessions = arrayfun(@(k) sprintf('ses-%d',k),2:7,'UniformOutput',false);
H.behavior_file = getenv('STEADY_UNSTEADY_HZNU_BEHAVIOR');
if isempty(H.behavior_file)
    P = project_paths();
    H.behavior_file = fullfile(P.data.root,'HZNU','Behavioral data.xlsx');
end
H.onset_shift_seconds = -10;       % Existing Zirui onset convention.
H.stimulus_duration = 2;
H.hrf_dt = .1;
end
