function L = dCholesky(A)

%DCHOLESKY  Dual Cholesky of A = As + Ai*ε (ε^2=0), As SPD.
% Output:
%   L(:,:,1) = Ls  (lower-triangular, As = Ls*Ls.')
%   L(:,:,2) = Li  (first-order dual correction)
%
% Implements Algorithm 5:
%   1) As = Ls*Ls.'   (chol lower)
%   2) B = 0.5 * Ai * (Ls.').^{-1}      (i.e., B = 0.5 * Ai / Ls.')
%   3) Build skew P by columns from right to left:
%        P(1:t-1,t) = Ls(1:t-1,1:t-1) \ B(1:t-1,t),
%        P(t,1:t-1) = -P(1:t-1,t).'
%   4) Li = B - Ls*P
%
%   If you're using this code, please cite the paper:
%   R. Xu, Y. Wei, H. Yan, "LU decomposition and generalized
%   Autonne–Takagi decomposition of dual matrices and their applications",
%   Linear and Multilinear Algebra, 2025: 1–23.
%
%   Written by Renjie Xu

    % ---------------- checks & prep ----------------
    if ndims(A) ~= 3 || size(A,3) ~= 2
        error('dCholesky:badInput','A must be n×n×2 with As=A(:,:,1), Ai=A(:,:,2).');
    end
    [n,n2,~] = size(A);
    if n ~= n2, error('dCholesky:square','As must be square.'); end

    As = A(:,:,1);
    Ai = A(:,:,2);
    As = (As + As.')/2;

    % ---------------- Step 1: chol (lower) ----------------
    try
        Ls = chol(As, 'lower');
    catch ME
        error('dCholesky:notSPD','As must be symmetric positive definite. Original error: %s', ME.message);
    end

    % ---------------- Step 2: B = 0.5 * Ai / Ls.' ----------------
    B = 0.5 * (Ai / Ls.');     % n×n

    % ---------------- Step 3: build P (skew) ----------------
    P = zeros(n, n, 'like', As);
    for t = n:-1:2
        if t > 1
            Lt = Ls(1:t-1, 1:t-1);        
            bt = B(1:t-1, t);
            P(1:t-1, t) = Lt \ bt;
            P(t, 1:t-1) = -P(1:t-1, t).';
        end
    end

    % ---------------- Step 4: Li = B - Ls*P ----------------
    Li = B - Ls*P;

    % ---------------- pack output ----------------
    L = zeros(n, n, 2, 'like', As);
    L(:,:,1) = Ls;
    L(:,:,2) = Li;
end


% function L = dCholesky(A)
% [n,~,~]=size(A);
% Ltemp = chol(A(:,:,1));
% L = Ltemp';
% Ai = A(:,:,2);
% B = (Ai/2)*pinv(L');
% 
% P = zeros(n,n);
% 
% for i = n:-1:2
%     P(1:i-1,i) = pinv(L(1:i-1,1:i-1))*B(1:i-1,i);
%     P(i,1:i-1)=-P(1:i-1,i)';
% end
% 
% L(:,:,2) = B-L*P;
% L(:,:,1) = L(:,:,1);
% end