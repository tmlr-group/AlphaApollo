function alphaapollo_topology_evaluate(candidate_path, result_path)
%ALPHAAPOLLO_TOPOLOGY_EVALUATE Recompute metrics without changing density.

candidate = jsondecode(fileread(char(candidate_path)));
action = candidate.action;
if candidate.iteration == 0
    action = struct( ...
        'penalization', candidate.problem.penalization, ...
        'filter_radius', candidate.problem.filter_radius, ...
        'move_limit', 0.2, ...
        'projection_beta', 0.0, ...
        'strategy', 'initialize');
end
[density, metrics] = alphaapollo_topology_kernel( ...
    candidate.problem, candidate.density, action, false);
result = struct( ...
    'density_unchanged', isequal(density, candidate.density), ...
    'metrics', metrics, ...
    'engine_version', version);
write_json(result_path, result);
end


function write_json(path, value)
encoded = jsonencode(value);
file_id = fopen(char(path), 'w', 'n', 'UTF-8');
if file_id == -1
    error('AlphaApollo:EvaluationFile', 'Could not open the evaluation output file.');
end
cleanup = onCleanup(@() fclose(file_id));
written = fwrite(file_id, char(encoded), 'char');
if written ~= strlength(encoded)
    error('AlphaApollo:EvaluationFile', 'Could not write the complete evaluation.');
end
end
