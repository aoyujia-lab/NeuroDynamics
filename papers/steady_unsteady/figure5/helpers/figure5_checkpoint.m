function value = figure5_checkpoint(file, key, compute)
% Publish a completed unit with a same-directory rename. A partial save is never read.
if isfile(file)
    S=load(file,'key','value');
    assert(isfield(S,'key') && isequaln(S.key,key), ...
        'Checkpoint inputs differ from this run: %s. Use a new output root.',file);
    value=S.value;
    return
end
folder=fileparts(file);
if ~isfolder(folder), mkdir(folder); end
value=compute();
temp=[tempname(folder) '.mat'];
cleanup=onCleanup(@() remove_temp(temp));
save(temp,'key','value','-v7');
[ok,msg]=movefile(temp,file,'f');
assert(ok,'Could not publish %s: %s',file,msg);
end

function remove_temp(file)
if isfile(file), delete(file); end
end
