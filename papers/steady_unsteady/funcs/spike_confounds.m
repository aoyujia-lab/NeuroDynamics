function T = spike_confounds(dataset,subject,session,n)
% Input columns are Power FD (mm) and standardized DVARS.
P=project_paths();
root=project_location('STEADY_UNSTEADY_SPIKE_ROOT',fullfile(P.data.root,'confounds'));
if strcmp(dataset,'HZNU')
    prepared=project_location('STEADY_UNSTEADY_HZNU_ROOT',fullfile(P.data.root,'Results','HZNU_MATLAB'));
    root=fullfile(prepared,'confounds');
end
folder=fullfile(root,dataset,subject,session);
file=fullfile(folder,'confounds.tsv');
if ~isfile(file)
    files=dir(fullfile(folder,'func','*confounds_timeseries.tsv'));
    assert(isscalar(files),'Expected one confounds file in %s.',folder);
    file=fullfile(files.folder,files.name);
end
T=readtable(file,'FileType','text','Delimiter','\t','TreatAsMissing','n/a');
if ~strcmp(dataset,'ZJU') && height(T)==n+10
    T=T(11:end,:);
end
assert(height(T)==n,'Confounds must match the retained scan.');
end
