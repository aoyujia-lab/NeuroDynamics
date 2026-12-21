function V = spectral_plot_style(C)
%% Visualization
% Independent plots only. Edit fonts, physical sizes (cm), colors and line widths here.
V.font = 'Arial';
V.font_pt = 6.5;
V.tick_pt = 6;
V.figure_color = [1 1 1];
V.axes_color = [.20 .20 .20];
V.axes_width = .55;
V.tick_length = [.025 .025];
V.colors = [.42 .46 .50; .18 .36 .80; .88 .29 .20];
V.condition_names = {'Rest', 'Steady', 'Unsteady'};
V.line_style = '-';
V.line_width = 1.1;
V.curve_order = [1 3 2];
V.ci_level = .95;
V.shade_alpha = .12;
V.guide_color = [.70 .70 .70];
V.guide_width = .45;
V.guide_style = ':';
V.zero_style = '--';
V.frequency_scale = 'log';
V.frequency_limits = C.psd.freq_range;
V.frequency_ticks = [.01 .02 .04 1/12 1/8 .25];
V.frequency_labels = {'0.01','0.02','0.04','0.083','0.125','0.25'};
V.frequency_tick_angle = 0;
V.spectrum_limits = {[], [], []};
% [left bottom right top] margins in cm: the three frequency axes align exactly.
V.spectrum_margins_cm = [1.10 .95 .25 .18];
V.condition_angle = 45;
V.stat_axes = [.30 .37 .66 .60];
V.deviation_low_extra_left_cm = .15;
V.stat_limits = repmat({[]}, 1, 10);
V.point_size = 1.75;
V.point_alpha = .65;
V.point_marker = 'o';
V.paired_color = [.82 .82 .82];
V.paired_width = .30;
V.paired_alpha = .48;
V.jitter = .085;
V.summary_color = [0 0 0];
V.summary_width = 1.0;
V.summary_size = 2.1;
V.summary_cap = .65;
V.stat_bottom_padding = .08;
V.stat_top_padding = .65;
V.bracket_color = [.35 .35 .35];
V.bracket_width = .45;
V.bracket_offset = .07;
V.bracket_step = .20;
V.bracket_height = .025;
% Offsets from the bracket's horizontal line, as fractions of the data span.
V.star_offset = -.09;
V.ns_offset = .002;               % Raise the lower-case label independently of the stars.
V.star_pt = 6;
V.ns_pt = 5;
V.q_thresholds = [.05 .01 .001];
V.map_q = .05;
V.map_limit = 10;                % Common linear t scale; values beyond +/-10 saturate.
V.map_anchors = [.02 .22 .60; .08 .45 .76; .96 .96 .96; .94 .36 .12; .65 .02 .08];
V.map_ncolors = 256;
V.map_gray = [.8 .8 .8];
V.surface_positions = [.005 .505 .49 .49; .505 .505 .49 .49; ...
                       .005 .005 .49 .49; .505 .005 .49 .49];
V.surface_azimuth = [-90 90 90 -90];
V.surface_elevation = 0;
V.surface_ambient = .60;
V.surface_diffuse = .50;
V.surface_specular = 0;
V.surface_lighting = 'gouraud';
V.surface_material = 'dull';
V.surface_light = 'headlight';
V.resolution = 600;

% [width height], cm. Rows: raw PSD, fitted PLE, PLE-removed spectrum.
V.spectrum_size_cm = [7.90 5.20; 7.90 3.20; 7.90 5.20];
% Raw four bands; background/exponent; deviation four bands.
V.stat_size_cm = [repmat([2.57 3.00],4,1); repmat([2.57 3],2,1); ...
                  repmat([2.57 3.00],4,1)];
V.map_size_cm = [2.15 1.45];
V.colorbar_size_cm = [3.0 .12];
V.spectrum_ylabels = {'PSD ((%BOLD)^{2}/Hz)','PSD ((%BOLD)^{2}/Hz)','PSD deviation ((%BOLD)^{2}/Hz)'};
V.stat_ylabels = [repmat({'10^{-3} (%BOLD)^{2}'}, 1, 4), {'(%BOLD)^{2}/Hz','Exponent'}, ...
                 repmat({'10^{-3} (%BOLD)^{2}'}, 1, 4)];
V.spectrum_stems = {'A_raw_psd','C1_fitted_ple','C2_ple_deviation'};
V.stat_stems = {'B1_raw_low','B2_raw_083','B3_raw_125','B4_raw_broad', ...
    'D1_background','D2_exponent','E1_deviation_low','E2_deviation_083', ...
    'E3_deviation_125','E4_deviation_broad'};
end
