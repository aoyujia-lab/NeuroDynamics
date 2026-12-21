function plot_cortical_views(fig,surfaces,values,colors,V)
% Render the lateral and medial views of the same parcel statistic.
for view_index=1:4
    h=1+mod(view_index-1,2); parcel=surfaces(h).labels;
    face_colors=repmat(V.map_gray,numel(parcel),1);
    index=find(parcel>0); t=values(parcel(index)+surfaces(h).roi_offset);
    index=index(isfinite(t)); t=t(isfinite(t));
    color_index=1+round((V.map_ncolors-1)*(max(-V.map_limit,min(V.map_limit,t))+V.map_limit)/(2*V.map_limit));
    face_colors(index,:)=colors(color_index,:);
    ax=axes(fig,'Position',V.surface_positions(view_index,:));
    patch(ax,'Vertices',surfaces(h).vertices,'Faces',surfaces(h).faces, ...
        'FaceVertexCData',face_colors,'FaceColor','flat','EdgeColor','none', ...
        'FaceLighting',V.surface_lighting,'AmbientStrength',V.surface_ambient, ...
        'DiffuseStrength',V.surface_diffuse,'SpecularStrength',V.surface_specular);
    axis(ax,'equal'); axis(ax,'tight'); axis(ax,'off');
    view(ax,V.surface_azimuth(view_index),V.surface_elevation);
    camlight(ax,V.surface_light); material(ax,V.surface_material);
end
end
