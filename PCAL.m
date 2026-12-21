function [F, Obj] = PCAL(X, k, m, alpha, beta, lambda, seed)

if nargin < 7
    seed = 11;
end

maxIters = 100;
nView = length(X);
nSample = size(X{1}, 2);
Obj = zeros(1, maxIters);

G = eye(m, k);
F = eye(k, nSample);

%% Initialization
for v = 1:nView
    X{v} = mapstd(X{v}, 0, 1);
end

XX = vertcat(X{:});

rng(seed, 'twister');

[XU, ~, ~] = svds(XX', m);

IDX = kmeans(XU, m, ...
    'MaxIter', 100, 'Replicates', 5);

C = zeros(m, nSample);

for i = 1:nSample
    C(IDX(i), i) = 1;
end

clear XX XU IDX

if mod(m, k) ~= 0
    error('The number of anchors must be divisible by k.');
end

h = m/k;
Y = kron(eye(k), ones(1, h));

A = cell(1, nView);
P = cell(1, nView);
E = cell(1, nView);

Im = eye(m);

H = C*C' + alpha*Im;

for v = 1:nView

    E{v} = zeros(k, m);

    A{v} = (X{v}*C') / H;

    [Up, ~, Vp] = svd(A{v}*Y', 'econ');

    P{v} = Up*Vp';

end

%% Alternating optimization
for t = 1:maxIters

    % Update A
    H = C*C' + alpha*Im;

    parfor v = 1:nView

        B = Y + E{v};

        A{v} = (X{v}*C' + alpha*P{v}*B) / H;

    end

    % Update P
    for v = 1:nView

        B = Y + E{v};

        [Up, ~, Vp] = svd(A{v}*B', 'econ');

        P{v} = Up*Vp';

    end

    % Update C
    leftC = lambda*Im;
    rightC = lambda*G*F;

    for v = 1:nView

        leftC = leftC + A{v}'*A{v};

        rightC = rightC + A{v}'*X{v};

    end

    C = leftC \ rightC;

    % Update E
    parfor v = 1:nView

        E{v} = alpha/(alpha + beta)*(P{v}'*A{v} - Y);

    end

    % Update G
    J = C*F';

    [Ug, ~, Vg] = svd(J, 'econ');

    G = Ug*Vg';

    % Update F
    F = zeros(k, nSample);

    for i = 1:nSample

        Dis = zeros(k, 1);

        for j = 1:k
            Dis(j) = norm(C(:, i) - G(:, j))^2;
        end

        [~, r] = min(Dis);

        F(r, i) = 1;

    end

    % Objective function
    obj1 = 0;
    obj2 = 0;
    obj3 = 0;

    for v = 1:nView

        obj1 = obj1 + norm(X{v} - A{v}*C, 'fro')^2;

        obj2 = obj2 + norm(A{v} - P{v}*(Y + E{v}), 'fro')^2;

        obj3 = obj3 + norm(E{v}, 'fro')^2;

    end

    Obj(t) = obj1 + alpha*obj2 + beta*obj3 ...
        + lambda*norm(C - G*F, 'fro')^2;

    % Convergence
    if t > 1

        relchg = abs(Obj(t-1) - Obj(t)) / max(abs(Obj(t-1)), eps);

        if relchg < 1e-3 || Obj(t) < 1e-10
            break;
        end

    end

end

Obj = Obj(1:t);

end