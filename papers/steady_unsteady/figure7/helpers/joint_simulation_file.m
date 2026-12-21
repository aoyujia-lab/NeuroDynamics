function file = joint_simulation_file(P)
% The simulation MAT name is shared with the archived 20-seed run.
name='figure6_joint_intensity_results.mat';
archive=fullfile('simulation_results_joint_intensity_0to0p5_step0p05','full');
folders={fullfile(P.data.root,'simulation'),fullfile(P.results.root,archive), ...
    fullfile(P.code.paper,'figure7','network','results',archive)};
for k=1:numel(folders)
    file=fullfile(folders{k},name);
    if isfile(file), return; end
end
end
