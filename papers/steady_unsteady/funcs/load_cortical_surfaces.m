function surfaces = load_cortical_surfaces(atlas_name)
% Global ROI indices are retained for both atlases (BN cortical parcels are 1:210).
atlas_root = getenv('STEADY_UNSTEADY_ATLAS_ROOT');
if isempty(atlas_root), P = project_paths(); atlas_root = P.data.atlas; end
hemi = {'L','R'};
structures = {'CORTEX_LEFT','CORTEX_RIGHT'};
for ih = 1:2
    if strcmp(atlas_name, 'Glasser')
        atlas_dir = fullfile(atlas_root,'Glasser_Template');
        prefix = ['Q1-Q6_RelatedParcellation210.' hemi{ih}];
        c = cifti_read(fullfile(atlas_dir, [prefix '.CorticalAreas_dil_Colors.32k_fs_LR.dlabel.nii']));
        labels = double(cifti_struct_dense_extract_surface_data(c, structures{ih}));
        g = gifti(fullfile(atlas_dir, [prefix '.inflated_MSMAll_2_d41_WRN_DeDrift.32k_fs_LR.surf.gii']));
        offset = 180*(ih-1);
    else
        atlas_dir = fullfile(atlas_root,'BN_Atlas_freesurfer','fsaverage','fsaverage_LR32k');
        labels_gifti = gifti(fullfile(atlas_dir, ['fsaverage.' hemi{ih} '.BN_Atlas.32k_fs_LR.label.gii']));
        labels = double(labels_gifti.cdata);
        g = gifti(fullfile(atlas_dir, ['fsaverage.' hemi{ih} '.inflated.32k_fs_LR.surf.gii']));
        offset = 0;
    end
    surfaces(ih).vertices = double(g.vertices);
    surfaces(ih).faces = double(g.faces);
    surfaces(ih).labels = mode(labels(surfaces(ih).faces),2);
    surfaces(ih).roi_offset = offset;
end
end
