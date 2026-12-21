function copy_figure_tables(source,destination,patterns)
% Copy explicitly selected numerical tables and accompanying methods notes.
if ~isfolder(destination), mkdir(destination); end
for pattern = string(patterns(:))'
    files = dir(fullfile(source,pattern));
    files = files(~[files.isdir]);
    assert(~isempty(files),'Missing figure result: %s',fullfile(source,pattern));
    for k = 1:numel(files)
        [ok,message] = copyfile(fullfile(files(k).folder,files(k).name),destination);
        assert(ok,'Could not export %s: %s',files(k).name,message);
    end
end
end
