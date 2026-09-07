function [density, metrics] = alphaapollo_topology_kernel(problem, density, action, do_update)
%ALPHAAPOLLO_TOPOLOGY_KERNEL Evaluate or update one rectangular bridge design.

nelx = problem.nelx;
nely = problem.nely;
volume_fraction = problem.volume_fraction;
evaluation_penalization = problem.penalization;
update_penalization = action.penalization;
filter_radius = action.filter_radius;
move_limit = action.move_limit;
projection_beta = action.projection_beta;
load_weights = reshape(problem.load_weights, 1, []);

if ~isequal(size(density), [nely, nelx])
    error('AlphaApollo:TopologyShape', 'Density dimensions do not match the problem.');
end
if numel(load_weights) ~= 3 || any(~isfinite(load_weights)) || ...
        any(load_weights <= 0) || abs(sum(load_weights) - 1) > 1e-6
    error('AlphaApollo:LoadWeights', 'Load weights must be three positive values summing to one.');
end

if do_update
    [~, element_energy] = solve_load_cases( ...
        density, update_penalization, nelx, nely);
    sensitivity = zeros(nely, nelx);
    update_weights = load_weights;
    if strcmp(action.strategy, 'strengthen_wind')
        update_weights(3) = update_weights(3) + 0.25;
        update_weights = update_weights / sum(update_weights);
    end
    for load_index = 1:3
        energy = reshape(element_energy(:, load_index), nely, nelx);
        sensitivity = sensitivity - update_weights(load_index) * update_penalization * ...
            (1 - 1e-9) * density .^ (update_penalization - 1) .* energy;
    end
    kernel = density_filter(filter_radius);
    normalization = conv2(ones(nely, nelx), kernel, 'same');
    sensitivity = conv2(density .* sensitivity, kernel, 'same') ./ ...
        max(1e-9, density .* normalization);
    if strcmp(action.strategy, 'recover_islands')
        density = 0.95 * density + 0.05 * ...
            conv2(density, kernel, 'same') ./ normalization;
    end
    density = optimality_update( ...
        density, sensitivity, volume_fraction, move_limit);
    if projection_beta > 0
        density = volume_preserving_projection( ...
            density, volume_fraction, projection_beta);
    end
    density = correct_volume(density, volume_fraction);
end

% Acceptance always uses this fixed reference model. Update hyperparameters may
% change between rounds, but the reported objective remains comparable.
[displacements, element_energy] = solve_load_cases( ...
    density, evaluation_penalization, nelx, nely);
load_compliances = zeros(1, 3);
material_stiffness = 1e-9 + density .^ evaluation_penalization * (1 - 1e-9);
for load_index = 1:3
    energy = reshape(element_energy(:, load_index), nely, nelx);
    load_compliances(load_index) = sum(material_stiffness .* energy, 'all');
end

metrics = struct( ...
    'compliance', sum(load_weights .* load_compliances), ...
    'load_compliances', load_compliances, ...
    'max_displacement', max(abs(displacements), [], 'all'), ...
    'volume_fraction', mean(density, 'all'), ...
    'gray_fraction', mean(density > 0.1 & density < 0.9, 'all'));
end


function [displacements, element_energy] = solve_load_cases(density, penalization, nelx, nely)
young_full = 1.0;
young_void = 1e-9;
poisson = 0.3;
element_stiffness = quad_stiffness(poisson);

node_numbers = reshape(1:(1 + nelx) * (1 + nely), 1 + nely, 1 + nelx);
element_dofs = reshape(2 * node_numbers(1:end-1, 1:end-1) + 1, nelx * nely, 1);
element_dofs = repmat(element_dofs, 1, 8) + ...
    repmat([0, 1, 2 * nely + [2, 3, 0, 1], -2, -1], nelx * nely, 1);
row_indices = reshape(kron(element_dofs, ones(8, 1))', 64 * nelx * nely, 1);
column_indices = reshape(kron(element_dofs, ones(1, 8))', 64 * nelx * nely, 1);
stiffness_values = reshape(element_stiffness(:) * ...
    (young_void + density(:)'.^penalization * (young_full - young_void)), ...
    64 * nelx * nely, 1);
stiffness = sparse(row_indices, column_indices, stiffness_values);
stiffness = (stiffness + stiffness') / 2;

degree_count = 2 * (nelx + 1) * (nely + 1);
loads = sparse(degree_count, 3);
center_node = node_numbers(1, 1 + round(nelx / 2));
offset_node = node_numbers(1, 1 + round(3 * nelx / 4));
loads(2 * center_node, 1) = -1;
loads(2 * offset_node, 2) = -1;
wind_nodes = node_numbers(1:(1 + floor(nely / 2)), end);
loads(2 * wind_nodes - 1, 3) = 1 / numel(wind_nodes);

left_support = node_numbers(end, 1);
right_support = node_numbers(end, end);
fixed_dofs = [2 * left_support - 1, 2 * left_support, 2 * right_support];
free_dofs = setdiff(1:degree_count, fixed_dofs);
displacements = zeros(degree_count, 3);
displacements(free_dofs, :) = stiffness(free_dofs, free_dofs) \ loads(free_dofs, :);

element_energy = zeros(nelx * nely, 3);
for load_index = 1:3
    % MATLAB collapses matrix-valued row subscripts when the column
    % subscript is scalar. Rebuild the element-by-DOF layout explicitly.
    local_displacement = reshape( ...
        displacements(element_dofs(:), load_index), nelx * nely, 8);
    element_energy(:, load_index) = sum( ...
        (local_displacement * element_stiffness) .* local_displacement, 2);
end
end


function stiffness = quad_stiffness(poisson)
coefficients = [ ...
    1 / 2 - poisson / 6, ...
    1 / 8 + poisson / 8, ...
    -1 / 4 - poisson / 12, ...
    -1 / 8 + 3 * poisson / 8, ...
    -1 / 4 + poisson / 12, ...
    -1 / 8 - poisson / 8, ...
    poisson / 6, ...
    1 / 8 - 3 * poisson / 8];
stiffness = 1 / (1 - poisson^2) * [ ...
    coefficients(1), coefficients(2), coefficients(3), coefficients(4), coefficients(5), coefficients(6), coefficients(7), coefficients(8); ...
    coefficients(2), coefficients(1), coefficients(8), coefficients(7), coefficients(6), coefficients(5), coefficients(4), coefficients(3); ...
    coefficients(3), coefficients(8), coefficients(1), coefficients(6), coefficients(7), coefficients(4), coefficients(5), coefficients(2); ...
    coefficients(4), coefficients(7), coefficients(6), coefficients(1), coefficients(8), coefficients(3), coefficients(2), coefficients(5); ...
    coefficients(5), coefficients(6), coefficients(7), coefficients(8), coefficients(1), coefficients(2), coefficients(3), coefficients(4); ...
    coefficients(6), coefficients(5), coefficients(4), coefficients(3), coefficients(2), coefficients(1), coefficients(8), coefficients(7); ...
    coefficients(7), coefficients(4), coefficients(5), coefficients(2), coefficients(3), coefficients(8), coefficients(1), coefficients(6); ...
    coefficients(8), coefficients(3), coefficients(2), coefficients(5), coefficients(4), coefficients(7), coefficients(6), coefficients(1)];
end


function kernel = density_filter(radius)
span = ceil(radius) - 1;
[horizontal, vertical] = meshgrid(-span:span, -span:span);
kernel = max(0, radius - sqrt(horizontal.^2 + vertical.^2));
end


function updated = optimality_update(density, sensitivity, target, move_limit)
lower = 0;
upper = 1e9;
while (upper - lower) / (upper + lower + eps) > 1e-6
    multiplier = (lower + upper) / 2;
    updated = max(0.001, max( ...
        density - move_limit, min(1.0, min( ...
        density + move_limit, density .* sqrt(max(0, -sensitivity / multiplier))))));
    if mean(updated, 'all') > target
        lower = multiplier;
    else
        upper = multiplier;
    end
end
end


function projected = volume_preserving_projection(density, target, beta)
lower = 0;
upper = 1;
for iteration = 1:60
    threshold = (lower + upper) / 2;
    projected = (tanh(beta * threshold) + tanh(beta * (density - threshold))) ./ ...
        (tanh(beta * threshold) + tanh(beta * (1 - threshold)));
    if mean(projected, 'all') > target
        lower = threshold;
    else
        upper = threshold;
    end
end
end


function corrected = correct_volume(density, target)
lower = -1;
upper = 1;
for iteration = 1:60
    offset = (lower + upper) / 2;
    corrected = min(1, max(0.001, density + offset));
    if mean(corrected, 'all') > target
        upper = offset;
    else
        lower = offset;
    end
end
end
