function draw_figure2_frequency_clusters(frequency_results,C,panels,cluster_alpha)
fields = {'raw','ple_removed'};

% Plot formatting for the frequency-resolved contrasts.
V.font = 'Arial';
V.font_size = 6.5;
V.title_size = 7.5;
V.legend_size = 5.5;
V.colors = [.18 .36 .80; .88 .29 .20; .42 .46 .50];
V.line_width = .9;
V.line_style = '-';
V.shade_alpha = .10;
V.axis_width = .55;
V.axis_color = [.2 .2 .2];
V.axis_box = 'off';
V.tick_direction = 'out';
V.zero_style = ':';
V.zero_color = [.7 .7 .7];
V.legend_location = 'northeast';
V.frequency_limits = {C.psd.freq_range, [C.psd.freq_range(1) .5], C.psd.freq_range};
V.frequency_ticks = {[.01 .05 .10 .15 .20 .25], [.01 .1 .2 .3 .4 .5], [.01 .05 .10 .15 .20 .25]};
V.cluster_line_width = 1.7;
V.cluster_positive_marker = '^';
V.cluster_negative_marker = 'v';
V.cluster_marker_size = 3.5;
V.direction_key_size = 5.5;
V.pointwise_alpha = .05;
V.pointwise_line_width = .55;
V.pointwise_color_weight = .55;
V.significance_key_cm = [6.8 .86];
V.cluster_lane_gap = .09;
V.bottom_padding = .16;
V.top_padding = .08;
V.figure_color = 'w';
V.single_cm = [8.65 5.45];
V.margins_cm = [.95 .76 .25 .48];  % [left bottom right top]
V.single_axes = [V.margins_cm(1:2),V.single_cm-V.margins_cm(1:2)-V.margins_cm(3:4)] ...
    ./[V.single_cm V.single_cm];
V.resolution = 600;
V.titles = {'Absolute PSD contrast', 'PSD deviation contrast'};
V.ylabels = {'\Delta PSD ((%BOLD)^{2}/Hz)', '\Delta deviation ((%BOLD)^{2}/Hz)'};

if ~isfolder(panels), mkdir(panels); end
for id = 1:numel(frequency_results)
    plot_folder = panels;
    if id > 1 || strcmp(frequency_results(id).name,'HZNU'), plot_folder = fullfile(panels, frequency_results(id).name); end
    if ~exist(plot_folder,'dir'), mkdir(plot_folder); end
    separate_legend = strcmp(frequency_results(id).name,'UESTC');
    axes_position = V.single_axes;
    if separate_legend, axes_position(4) = axes_position(4)-.10; end
    for scale = 1:2
        S = frequency_results(id).(fields{scale});
        nPair = size(S.pairs, 1);
        x = repmat(S.freq, 1, nPair);
        group = repmat(1:nPair, numel(S.freq), 1);
        fig = figure('Visible', 'off', 'Color', V.figure_color, ...
            'Units', 'centimeters', 'Position', [2 2 V.single_cm]);
        g = gramm('x', x(:), 'y', S.estimate(:), 'color', group(:));
        g.geom_line();
        g.set_color_options('map', V.colors(1:nPair, :), 'n_color', nPair, 'n_lightness', 1);
        g.set_line_options('base_size', V.line_width, 'styles', {V.line_style});
        g.set_text_options('font', V.font, 'base_size', V.font_size);
        g.set_names('x', 'Frequency (Hz)', 'y', '');
        g.set_layout_options('position', axes_position, 'legend', false, 'redraw', false, ...
            'margin_width', [0 0], 'margin_height', [0 0]);
        g.set_parent(fig);
        g.draw();
        ax = g.facet_axes_handles;
        hold(ax, 'on');
        lower = min(S.ci(:, :, 1), [], 'all');
        upper = max(S.ci(:, :, 2), [], 'all');
        span = upper-lower;
        legend_lines = gobjects(nPair, 1);
        for ip = 1:nPair
            fill(ax, [S.freq; flipud(S.freq)], [S.ci(:, ip, 1); flipud(S.ci(:, ip, 2))], ...
                V.colors(ip, :), 'FaceAlpha', V.shade_alpha, 'EdgeColor', 'none', 'HandleVisibility', 'off');
            lane = lower-ip*V.cluster_lane_gap*span;
            color = V.colors(ip, :);
            cutoff = [S.ci(:,ip,1)-S.estimate(:,ip), S.ci(:,ip,2)-S.estimate(:,ip)];
            threshold_color = V.pointwise_color_weight*color + (1-V.pointwise_color_weight);
            threshold_lines = plot(ax,S.freq,cutoff,'--', ...
                'Color',threshold_color,'LineWidth',V.pointwise_line_width,'HandleVisibility','off');
            uistack(threshold_lines,'bottom');
            clusters = S.clusters{ip};
            for k = 1:numel(clusters)
                if clusters(k).p_cluster < cluster_alpha
                    endpoints = S.freq([clusters(k).start_idx clusters(k).end_idx]);
                    marker = V.cluster_positive_marker;
                    if strcmp(clusters(k).direction,'neg'), marker = V.cluster_negative_marker; end
                    plot(ax, endpoints, [lane lane], 'Color', color, ...
                        'LineWidth', V.cluster_line_width, 'HandleVisibility', 'off');
                    plot(ax, mean(endpoints), lane, 'LineStyle','none', 'Marker', marker, ...
                        'Color', color, 'MarkerFaceColor',color, 'MarkerSize', V.cluster_marker_size, ...
                        'HandleVisibility', 'off');
                end
            end
            legend_lines(ip) = plot(ax, NaN, NaN, V.line_style, ...
                'Color', V.colors(ip, :), 'LineWidth', V.line_width);
        end
        uistack(findobj(ax, 'Type', 'patch'), 'bottom');
        yline(ax, 0, V.zero_style, 'Color', V.zero_color, 'HandleVisibility', 'off');
        ylim(ax, [lower-(nPair*V.cluster_lane_gap+V.bottom_padding)*span, upper+V.top_padding*span]);
        axisIndex=id;
        if strcmp(frequency_results(id).name,'HZNU'), axisIndex=2; end
        set(ax, 'Position', axes_position, 'XScale', 'log', 'XLim', V.frequency_limits{axisIndex}, 'XTick', V.frequency_ticks{axisIndex}, ...
            'FontName', V.font, 'FontSize', V.font_size, 'LineWidth', V.axis_width, ...
            'XColor', V.axis_color, 'YColor', V.axis_color, 'Box', V.axis_box, 'TickDir', V.tick_direction);
        ylabel(ax,V.ylabels{scale},'Interpreter','tex','FontSize',V.font_size);
        panel_title = [frequency_results(id).name ': ' V.titles{scale}];
        names = strrep(S.contrast_names, '_minus_', ' − ');
        names = strrep(names, '_', ' ');
        if separate_legend
            annotation(fig,'textbox',[axes_position(1) .923 axes_position(3) .061], ...
                'String',panel_title,'FontName',V.font,'FontSize',V.title_size, ...
                'HorizontalAlignment','center','VerticalAlignment','middle','EdgeColor','none','Margin',0);
            key = legend(ax,legend_lines,names,'Location','northoutside','Orientation','horizontal', ...
                'NumColumns',nPair,'FontSize',V.legend_size,'Box','off');
        else
            title(ax,panel_title,'FontSize',V.title_size);
            key = legend(ax,legend_lines,names,'Location',V.legend_location,'FontSize',V.legend_size,'Box','off');
        end
        key.ItemTokenSize = [12 7];
        if separate_legend
            drawnow;
            key.Units = 'normalized';
            legend_size = key.Position(3:4);
            ax.Position = axes_position;
            key.Position = [axes_position(1)+(axes_position(3)-legend_size(1))/2, .847, legend_size];
        end
        name = [frequency_results(id).name '_' fields{scale} '_frequency_clusters'];
        export_figure(fig, fullfile(plot_folder, name), V.single_cm, V);
        close(fig);
    end
end
fig = figure('Visible','off','Color',V.figure_color,'Units','centimeters', ...
    'Position',[2 2 V.significance_key_cm]);
ax = axes(fig,'Position',[0 0 1 1],'XLim',[0 1],'YLim',[0 1],'Visible','off');
hold(ax,'on');
plot(ax,[.03 .15],[.72 .72],'--','Color',V.axis_color,'LineWidth',V.pointwise_line_width);
plot(ax,[.03 .15],[.28 .28],'-','Color',V.axis_color,'LineWidth',V.cluster_line_width);
text(ax,.18,.72,sprintf('Dashed lines: centered %.0f%% bootstrap interval',100*(1-V.pointwise_alpha)), ...
    'FontName',V.font,'FontSize',V.direction_key_size,'Color',V.axis_color,'Interpreter','none');
text(ax,.18,.28,sprintf('Cluster FWER p < %.2f   |   %s positive, %s negative', ...
    cluster_alpha,char(9650),char(9660)), ...
    'FontName',V.font,'FontSize',V.direction_key_size,'Color',V.axis_color,'Interpreter','none');
export_figure(fig,fullfile(panels,'frequency_significance_key'),V.significance_key_cm,V);
close(fig);
end

function export_figure(fig, stem, size_cm, ~)
export_panel(fig, [stem '.png'],size_cm);
end
