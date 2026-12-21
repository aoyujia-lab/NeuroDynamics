function figure2_uestc_maps(stats_ple, freq_out, brain_psd, C, panels, contrast)
%% Visualization
% Stored pair directions are Rest - Steady, Rest - Unsteady, Steady - Unsteady.
switch contrast
    case 'Steady_minus_Rest'
        pair = 1; direction = -1;
    case 'Unsteady_minus_Rest'
        pair = 2; direction = -1;
    case 'Steady_minus_Unsteady'
        pair = 3; direction = 1;
end
all_panels = pair == 1;
prefix = '';
if ~all_panels, prefix = [contrast '_']; end
V = spectral_plot_style(C);
if ~exist(panels, 'dir'), mkdir(panels); end
opengl software;
f = freq_out(:); n = stats_ple.meta.nSubj;
x = reshape(log(f/stats_ple.meta.reference_frequency), [], 1, 1);
background = reshape(stats_ple.brain.subject.background_level, 1, n, 3);
exponent = reshape(stats_ple.brain.subject.ple, 1, n, 3);
fitted = background.*exp(-x.*exponent);
spectra = {brain_psd, fitted, brain_psd-fitted};
if all_panels
    for k = 1:3, draw_spectrum(spectra{k}, f, k, panels, V); end
end

values = cell(1, 10); tests = cell(1, 10); regions = cell(1, 10);
for b = 1:4
    values{b} = 1000*stats_ple.brain.subject.absolute(:,:,b);
    tests{b} = stats_ple.brain.band(b).absolute;
    regions{b} = stats_ple.roi.band(b).absolute;
    values{b+6} = 1000*stats_ple.brain.subject.deviation(:,:,b);
    tests{b+6} = stats_ple.brain.band(b).deviation;
    regions{b+6} = stats_ple.roi.band(b).deviation;
end
values(5:6) = {stats_ple.brain.subject.background_level, stats_ple.brain.subject.ple};
tests(5:6) = {stats_ple.brain.background_level, stats_ple.brain.ple};
regions(5:6) = {stats_ple.roi.background_level, stats_ple.roi.ple};
colors = interp1(linspace(0,1,size(V.map_anchors,1)), V.map_anchors, linspace(0,1,V.map_ncolors));
surfaces = load_cortical_surfaces('Glasser');
original_stems = V.stat_stems;
for k = 1:10
    V.stat_stems{k} = [prefix original_stems{k}];
    if all_panels, draw_statistic(values{k}, tests{k}, k, panels, V); end
    t = direction*regions{k}.t_lmm(:,pair);
    t(regions{k}.p_perm_fdr(:,pair) >= V.map_q) = NaN;
    draw_map(surfaces, t, colors, k, panels, V);
end

% Export the color gradient separately; add its ticks and label manually.
fig = new_figure(V.colorbar_size_cm, V);
ax = axes(fig, 'Position', [0 0 1 1]);
image(ax, permute(colors, [3 1 2])); axis(ax, 'off');
save_panel(fig, fullfile(panels, 'brain_colorbar'), V.colorbar_size_cm, V);

end

%% Plotting functions
function fig = new_figure(size_cm, V)
fig = figure('Visible','off','Color',V.figure_color,'Units','centimeters', ...
    'Position',[2 2 size_cm],'Renderer','opengl');
end

function style_axes(ax, position, V)
set(ax,'Position',position,'FontName',V.font,'FontSize',V.tick_pt, ...
    'LineWidth',V.axes_width,'Box','off','TickDir','out','TickLength',V.tick_length, ...
    'XColor',V.axes_color,'YColor',V.axes_color,'XGrid','off','YGrid','off');
ax.XLabel.FontSize=V.font_pt; ax.YLabel.FontSize=V.font_pt;
title(ax,'');
end

function draw_spectrum(y,f,k,out,V)
size_cm=V.spectrum_size_cm(k,:); fig=new_figure(size_cm,V);
ax=axes(fig); hold(ax,'on');
if k<3, set(ax,'YScale','log'); end
[mu,lo,hi]=bootstrap_spectrum(y);
for c=1:3
    fill(ax,[f;flipud(f)],[lo(:,c);flipud(hi(:,c))],V.colors(c,:), ...
        'FaceAlpha',V.shade_alpha,'EdgeColor','none','HandleVisibility','off');
end
for c=V.curve_order
    plot(ax,f,mu(:,c),'Color',V.colors(c,:),'LineWidth',V.line_width);
end
xlabel(ax,'Frequency (Hz)'); ylabel(ax,V.spectrum_ylabels{k});
margin=V.spectrum_margins_cm;
pos=[margin(1)/size_cm(1),margin(2)/size_cm(2), ...
    1-(margin(1)+margin(3))/size_cm(1),1-(margin(2)+margin(4))/size_cm(2)];
style_axes(ax,pos,V);
set(ax,'XScale',V.frequency_scale,'XLim',V.frequency_limits,'XTick',V.frequency_ticks, ...
    'XTickLabel',V.frequency_labels,'XTickLabelRotation',V.frequency_tick_angle);
for peak=[1/12 1/8], xline(ax,peak,V.guide_style,'Color',V.guide_color,'LineWidth',V.guide_width); end
if k==3, yline(ax,0,V.zero_style,'Color',V.guide_color,'LineWidth',V.guide_width); end
if ~isempty(V.spectrum_limits{k}), ylim(ax,V.spectrum_limits{k}); end
if k<3
    limits=ylim(ax);
    ticks=sort(reshape([1;2;5]*10.^(floor(log10(limits(1))):ceil(log10(limits(2)))),1,[]));
    ticks=ticks(ticks>=limits(1) & ticks<=limits(2));
    if numel(ticks)>=2 && numel(ticks)<=7, set(ax,'YTick',ticks,'YTickLabel',compose('%g',ticks)); end
end
save_panel(fig,fullfile(out,V.spectrum_stems{k}),size_cm,V);
end

function draw_statistic(y, stats, k, out, V)
size_cm = V.stat_size_cm(k,:);
position = V.stat_axes;
if k == 7
    left_and_width_cm = position([1 3])*size_cm(1);
    size_cm(1) = size_cm(1)+V.deviation_low_extra_left_cm;
    left_and_width_cm(1) = left_and_width_cm(1)+V.deviation_low_extra_left_cm;
    position([1 3]) = left_and_width_cm/size_cm(1);
end
fig = new_figure(size_cm,V);
ax = axes(fig);
draw_paired_values(ax,y,V);
style_axes(ax,position,V);
ylabel(ax,V.stat_ylabels{k});
set(ax,'XLim',[.6 3.4],'XTick',1:3,'XTickLabel',V.condition_names,'XTickLabelRotation',V.condition_angle);
span=max(y(:))-min(y(:)); top=max(y(:));
ylim(ax,[min(y(:))-V.stat_bottom_padding*span top+V.stat_top_padding*span]);
if ~isempty(V.stat_limits{k}), ylim(ax,V.stat_limits{k}); end
pairs=[1 2;2 3;1 3]; order=[1 3 2]; hold(ax,'on');
for j=1:3
    xx=pairs(j,:); height=top+(V.bracket_offset+V.bracket_step*(j-1))*span;
    plot(ax,[xx(1) xx(1) xx(2) xx(2)],height+[0 -V.bracket_height -V.bracket_height 0]*span, ...
        'Color',V.bracket_color,'LineWidth',V.bracket_width);
    q=stats.pair(order(j)).p_perm_fdr;
    if q<V.q_thresholds(3), label='***'; elseif q<V.q_thresholds(2), label='**';
    elseif q<V.q_thresholds(1), label='*'; else, label='ns'; end
    label_offset = V.star_offset;
    label_pt = V.star_pt;
    if strcmp(label, 'ns')
        label_offset = V.ns_offset;
        label_pt = V.ns_pt;
    end
    label_y = height + (label_offset-V.bracket_height)*span;
    text(ax,mean(xx),label_y,label,'HorizontalAlignment','center', ...
        'VerticalAlignment','bottom','FontName',V.font,'FontSize',label_pt);
end
save_panel(fig,fullfile(out,V.stat_stems{k}),size_cm,V);
end

function draw_map(surfaces, values, colors, k, out, V)
fig=new_figure(V.map_size_cm,V);
plot_cortical_views(fig,surfaces,values,colors,V);
save_panel(fig,fullfile(out,[V.stat_stems{k} '_brain']),V.map_size_cm,V);
end

function save_panel(fig, stem, size_cm, ~)
export_panel(fig,[stem '.png'],size_cm);
close(fig);
end
