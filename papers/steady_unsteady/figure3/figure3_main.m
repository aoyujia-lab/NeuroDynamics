function [stats,regional] = figure3_main(options)
% Figure 3. UESTC additive model, parcel differences and effect sizes.
arguments
    options.Plot (1,1) logical = true
    options.Recalculate (1,1) logical = false
end
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup_paths();
[stats,regional] = figure3_analysis("main",options);
end
