function figure7_publish_definition(file, C, F, SC, D, J, plan, frequency)
% Commit the archive definition after all seed files have adopted the new design.
temporary = [tempname(fileparts(file)) '.mat'];
save(temporary, 'C', 'F', 'SC', 'D', 'J', 'plan', 'frequency', '-v7.3');
[ok, message] = movefile(temporary, file, 'f');
assert(ok, 'Could not update %s: %s', file, message);
end
