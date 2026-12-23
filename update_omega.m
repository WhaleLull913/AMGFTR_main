function omega = update_omega(S, S_v)
% Solve min ||p - U w||^2 s.t. w >= 0, sum(w)=1
p = S(:); % n^2 x 1
V = length(S_v);
n = size(S_v{1},1);

% 构造 U
U = zeros(n*n, V);
for v = 1:V
    U(:,v) = S_v{v}(:);
end

%% 二次规划参数
H = 2 * (U' * U);       % V x V
c = -2 * (U' * p);      % V x 1

% 约束: w >= 0, sum(w)=1
A = -eye(V);            % -w <= 0  ->  w >= 0
b = zeros(V,1);

Aeq = ones(1,V);        % sum(w)=1
beq = 1;

lb = []; ub = [];

% quadprog选项（推荐禁用输出）
options = optimoptions('quadprog','Display','off');

%% 求解
omega = quadprog(H, c, A, b, Aeq, beq, lb, ub, [], options);

end