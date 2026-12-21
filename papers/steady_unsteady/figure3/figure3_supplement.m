function [stats,regional] = figure3_supplement(options)
% S12–13. UESTC controls, HZNU spectra, fractions and peak replacement.
arguments
    options.Plot (1,1) logical = true
    options.Recalculate (1,1) logical = false
end
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup_paths();
options.HZ = preprocess_hznu();
[stats,regional] = figure3_analysis("supplement",options);
end
