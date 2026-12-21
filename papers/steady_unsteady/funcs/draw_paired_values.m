function draw_paired_values(ax,y,V)
% Connect repeated measurements and mark each condition's median and IQR.
x = (1:size(y,2))+linspace(-V.jitter,V.jitter,size(y,1))';
hold(ax,'on');
line_color = 1-V.paired_alpha*(1-V.paired_color);
plot(ax,x',y','Color',line_color,'LineWidth',V.paired_width);
for condition = 1:size(y,2)
    scatter(ax,x(:,condition),y(:,condition),V.point_size^2,V.colors(condition,:), ...
        'filled','Marker',V.point_marker,'MarkerFaceAlpha',V.point_alpha);
end
quartiles = prctile(y,[25 50 75],1);
errorbar(ax,1:size(y,2),quartiles(2,:),quartiles(2,:)-quartiles(1,:), ...
    quartiles(3,:)-quartiles(2,:),V.point_marker,'Color',V.summary_color, ...
    'MarkerFaceColor',V.summary_color,'MarkerSize',V.summary_size, ...
    'LineWidth',V.summary_width,'CapSize',3);
end
