function draw_figure2_coherence(C,S,f,brain,band_brain,B,R,F,pairs,panels)
A = F.raw;

V.font = 'Arial';
V.font_pt = 6.5;
V.legend_pt = 6;
V.legend_token = [12 7];
V.star_pt = 7;
V.ns_pt = 5;
V.colors = [.42 .46 .50; .18 .36 .80; .88 .29 .20];
V.contrast_colors = V.colors([2 3 1],:);
V.line_width = 1.1;
V.ci_alpha = .12;
V.axis_width = .55;
V.guide_color = [.72 .72 .72];
V.guide_width = .45;
V.point_size = 5;
V.point_alpha = .65;
V.jitter = .085;
V.pair_line_color = [.84 .84 .84];
V.pair_line_width = .30;
V.summary_width = .95;
V.summary_point = 2.5;
V.bracket_width = .45;
V.bracket_offset = .07;
V.bracket_step = .20;
V.bracket_height = .025;
V.star_offset = -.075;
V.ns_offset = .005;
V.cluster_lane_gap = .09;
V.cluster_width = 1.6;
V.cluster_marker_size = 3.5;
V.cluster_markers = {'v','^'};
V.map_limit = 10;
V.map_gray = [.8 .8 .8];
V.map_anchors = [.02 .22 .60; .08 .45 .76; .96 .96 .96; .94 .36 .12; .65 .02 .08];
V.map_views = [-90 90 90 -90];
V.map_positions = [.005 .505 .49 .49; .505 .505 .49 .49; .005 .005 .49 .49; .505 .005 .49 .49];
V.spectrum_cm = [7.90 5.20];
V.frequency_cm = [8.65 5.45];
V.stat_cm = [2.70 3.00];
V.map_cm = [2.15 1.45];
V.colorbar_cm = [3.00 .12];
V.spectrum_axes = [.15 .19 .82 .77];
V.frequency_axes = [.15 .17 .82 .79];
V.stat_axes = [.32 .33 .64 .64];
V.dpi = 600;
if ~isfolder(panels), mkdir(panels); end
opengl software;

% Raw coherence mean and 95% CI across subjects.
fig = new_figure(V.spectrum_cm);
[avg,lo,hi]=bootstrap_spectrum(brain);
[ax,h] = draw_curves(fig,f,avg,lo,hi,V.colors,V.spectrum_axes,V);
set(ax,'XScale','log','XLim',C.psd.freq_range,'XTick',[.01 .02 .04 1/12 1/8 .25], ...
    'XTickLabel',{'0.01','0.02','0.04','0.083','0.125','0.25'});
ylabel(ax,'Mean coherence');
limits = [min(lo,[],'all') max(hi,[],'all')];
ylim(ax,limits+[-.035 .045]*diff(limits));
for peak = [1/12 1/8]
    xline(ax,peak,':','Color',V.guide_color,'LineWidth',V.guide_width);
end
key = legend(ax,h,S.conditions,'Location','northwest','Box','off','FontSize',V.legend_pt);
key.ItemTokenSize = V.legend_token;
export_png(fig,panels,'A_raw_coherence',V);

% Four paired statistics and Steady minus Rest parcel maps.
surfaces = load_cortical_surfaces('Glasser');
colors = interp1(linspace(0,1,5),V.map_anchors,linspace(0,1,256));
for b = 1:4
    name = sprintf('B%d_%s',b,S.band_keys{b});
    draw_band(squeeze(band_brain(b,:,:)),B.q(b,:),pairs,S.conditions,panels,name,V);
    rows = (b-1)*C.data.nROI+(1:C.data.nROI);
    t = R.t(rows,1);
    t(R.q(rows,1)>=.05) = NaN;
    draw_map(t,surfaces,colors,panels,[name '_brain'],V);
end
fig = new_figure(V.colorbar_cm);
ax = axes(fig,'Position',[0 0 1 1]);
image(ax,permute(colors,[3 1 2])); axis(ax,'off');
export_png(fig,panels,'brain_colorbar',V);

% Frequency-resolved paired differences and significant sign-flip clusters.
fig = new_figure(V.frequency_cm);
[ax,h] = draw_curves(fig,f,A.estimate,A.ci(:,:,1),A.ci(:,:,2), ...
    V.contrast_colors,V.frequency_axes,V);
xlim(ax,C.psd.freq_range); xticks(ax,[.01 .05 .10 .15 .20 .25]);
ylabel(ax,'LMM coherence difference');
yline(ax,0,':','Color',V.guide_color);
low = min(A.ci(:,:,1),[],'all');
high = max(A.ci(:,:,2),[],'all');
span = high-low;
for c = 1:3
    lane = low-c*V.cluster_lane_gap*span;
    color = V.contrast_colors(c,:);
    for group = A.clusters{c}'
        if group.p_cluster >= F.cluster_options.cluster_alpha, continue; end
        limits = f([group.start_idx group.end_idx]);
        marker = V.cluster_markers{1+strcmp(group.direction,'pos')};
        plot(ax,limits,[lane lane],'-','Color',color,'LineWidth',V.cluster_width);
        plot(ax,mean(limits),lane,marker,'Color',color,'MarkerFaceColor',color, ...
            'MarkerSize',V.cluster_marker_size);
    end
end
ylim(ax,[low-.39*span high+.08*span]);
key = legend(ax,h,strrep(A.contrast_names,'_minus_',' − '), ...
    'Location','northeast','Box','off','FontSize',V.legend_pt);
key.ItemTokenSize = V.legend_token;
export_png(fig,panels,'C_frequency_clusters',V);

%% Plotting functions
end

function fig = new_figure(size_cm)
fig = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 size_cm]);
end

function [ax,h] = draw_curves(fig,f,y,lo,hi,colors,position,V)
x = repmat(f,1,size(y,2));
condition = repmat(1:size(y,2),numel(f),1);
g = gramm('x',x(:),'y',y(:),'color',condition(:));
g.geom_line();
g.set_color_options('map',colors,'n_color',size(y,2),'n_lightness',1);
g.set_line_options('base_size',V.line_width,'styles',{'-'});
g.set_text_options('font',V.font,'base_size',V.font_pt);
g.set_names('x','Frequency (Hz)','y','');
g.set_layout_options('position',position,'legend',false,'redraw',false, ...
    'margin_width',[0 0],'margin_height',[0 0]);
g.set_parent(fig); g.draw();
ax = g.facet_axes_handles;
style_axes(ax,position,V);
h = gobjects(1,size(y,2));
for c = 1:size(y,2)
    area = fill(ax,[f;flipud(f)],[lo(:,c);flipud(hi(:,c))],colors(c,:), ...
        'FaceAlpha',V.ci_alpha,'EdgeColor','none','HandleVisibility','off');
    uistack(area,'bottom');
    h(c) = plot(ax,NaN,NaN,'-','Color',colors(c,:),'LineWidth',V.line_width);
end
end

function draw_band(y,q,pairs,conditions,out,name,V)
fig = new_figure(V.stat_cm);
ax = axes(fig);
style_axes(ax,V.stat_axes,V);
x = (1:3)+linspace(-V.jitter,V.jitter,size(y,1))';
plot(ax,x',y','Color',V.pair_line_color,'LineWidth',V.pair_line_width);
quartile = prctile(y,[25 50 75]);
for c = 1:3
    scatter(ax,x(:,c),y(:,c),V.point_size,V.colors(c,:),'filled','MarkerFaceAlpha',V.point_alpha);
end
errorbar(ax,1:3,quartile(2,:),quartile(2,:)-quartile(1,:),quartile(3,:)-quartile(2,:), ...
    'ko','MarkerFaceColor','k','MarkerSize',V.summary_point,'LineWidth',V.summary_width,'CapSize',3);
top = max(y,[],'all'); bottom = min(y,[],'all'); span = top-bottom;
order = [1 3 2];
for j = 1:3
    p = order(j);
    a = pairs(p,1); b = pairs(p,2);
    level = top+(V.bracket_offset+(j-1)*V.bracket_step)*span;
    plot(ax,[a a b b],level+[0 1 1 0]*V.bracket_height*span, ...
        'Color',V.guide_color,'LineWidth',V.bracket_width);
    label = repmat('*',1,nnz(q(p)<[.05 .01 .001]));
    pt = V.star_pt; offset = V.star_offset;
    if isempty(label), label = 'ns'; pt = V.ns_pt; offset = V.ns_offset; end
    text(ax,mean([a b]),level+(V.bracket_height+offset)*span,label, ...
        'HorizontalAlignment','center','VerticalAlignment','bottom','FontName',V.font,'FontSize',pt);
end
set(ax,'XLim',[.6 3.4],'XTick',1:3,'XTickLabel',conditions,'XTickLabelRotation',45);
ylim(ax,[bottom-.08*span top+.68*span]);
ylabel(ax,'Mean coherence');
export_png(fig,out,name,V);
end

function draw_map(t,surfaces,colors,out,name,V)
fig = new_figure(V.map_cm);
for k = 1:4
    h = 1+mod(k-1,2);
    s = surfaces(h);
    face_colors = repmat(V.map_gray,numel(s.labels),1);
    faces = find(s.labels>0);
    values = t(s.labels(faces)+s.roi_offset);
    keep = isfinite(values);
    scaled = max(-1,min(1,values(keep)/V.map_limit));
    face_colors(faces(keep),:) = colors(1+round((size(colors,1)-1)*(scaled+1)/2),:);
    ax = axes(fig,'Position',V.map_positions(k,:));
    patch(ax,'Vertices',s.vertices,'Faces',s.faces,'FaceVertexCData',face_colors, ...
        'FaceColor','flat','EdgeColor','none','FaceLighting','gouraud', ...
        'AmbientStrength',.60,'DiffuseStrength',.50,'SpecularStrength',0);
    axis(ax,'equal'); axis(ax,'tight'); axis(ax,'off');
    view(ax,V.map_views(k),0); camlight(ax,'headlight'); material(ax,'dull');
end
export_png(fig,out,name,V);
end

function style_axes(ax,position,V)
set(ax,'Position',position,'FontName',V.font,'FontSize',V.font_pt, ...
    'LineWidth',V.axis_width,'TickDir','out','Box','off');
hold(ax,'on');
end

function export_png(fig,out,name,~)
size_cm = fig.Position(3:4);
export_panel(fig,fullfile(out,[name '.png']),size_cm);
close(fig);
end
