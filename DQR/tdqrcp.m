function [Q, R, pert] = tdqrcp(A)
% TDQRCP  Thin QR decomposition of a dual matrix with column pivoting.
%        A = As + Ai*ε,  ε^2 = 0,  As full column rank (n <= m).
% 
% Input:
%   A(:,:,1) = As ∈ R^{m×n}     (primal / standard part)
%   A(:,:,2) = Ai ∈ R^{m×n}     (dual part)
% 
% Output (thin form):
%   Q(:,:,1) = Qs ∈ R^{m×n},  Q(:,:,2) = Qi ∈ R^{m×n}
%   R(:,:,1) = Rs ∈ R^{n×n},  R(:,:,2) = Ri ∈ R^{n×n}
%   pert     = Ps ∈ R^{n×n}   (column permutation matrix from QRCP)
% 
% Satisfies up to O(ε):
%   As*Ps + Ai*Ps*ε  =  (Qs + Qi*ε) * (Rs + Ri*ε)
%
%
%
%   If you're using this code, please cite the papers:
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR decomposition of dual matrices and its application",
%   Applied Mathematics Letters, 2024, 156: 109144.
%
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR Decomposition of Dual Matrices and its Application to Traveling
%   Wave Identification in the Brain",
%   arXiv preprint arXiv:2404.13525, 2024.
%
%   Written by Renjie Xu


    % ---------- sizes & checks ----------
    [m,n,sz3] = size(A);
    if sz3 ~= 2, error('tdqrcp:badInput','A must be m-by-n-by-2.'); end
    if n > m,   error('tdqrcp:thinQR','Require n <= m (full column rank).'); end

    As = A(:,:,1);
    Ai = A(:,:,2);

    % ---------- Step 1: thin QRCP of As ----------
    % MATLAB: 'econ' + 3 outputs gives column pivoting
    [Qs, Rs, pert] = qr(As, 'econ');         % Qs: m×n, Rs: n×n, pert: n×n
    Q = zeros(m, n, 2, 'like', As);
    R = zeros(n, n, 2, 'like', As);
    Q(:,:,1) = Qs;    R(:,:,1) = Rs;

    % ---------- Step 2: init ----------
    P = zeros(n, n, 'like', As);             % Algorithm uses n×n P
    B = Qs.' * Ai * pert;                    % n×n
    tol = 10*eps(norm(Rs,'fro'));

    % ---------- Steps 3–8: build P column by column ----------
    if n >= 2
        for i = 1 : n-1
            % temp = B(i+1:n,i) - P(i+1:n,1:i-1) * Rs(1:i-1,i)
            temp = B(i+1:n, i);
            if i > 1
                temp = temp - P(i+1:n, 1:i-1) * Rs(1:i-1, i);
            end

            piv = Rs(i,i);
            if abs(piv) < tol
                % near-singular pivot → safe fallback; change to pinv if desired
                P(i+1:n, i) = 0;
            else
                P(i+1:n, i) = temp / piv;    % scalar divide → column vector
            end

            % skew-symmetric fill
            P(i, i+1:n) = -P(i+1:n, i).';
        end
    end

    % ---------- Step 10: Ri ----------
    Ri = B - P * Rs;                          % n×n

    % ---------- Step 9: Qi ----------
    % Qi = (I - Qs*Qs^T) * Ai * Ps * Rs^{-1} + Qs * P
    % Implement without forming I - Qs*Qs^T:
    %   Y  = (Ai*Ps)/Rs;     Qi = Y - Qs*(Qs.'*Y) + Qs*P
    Y  = (Ai * pert) / Rs;                     % m×n (solve upper-triangular)
    Qi = Y - Qs * (Qs.' * Y) + Qs * P;         % m×n

    % ---------- pack outputs ----------
    Q(:,:,2) = Qi;
    R(:,:,2) = Ri;
end


% function [Q,R,pert] = tdqrcp(A)
% [Q(:,:,1),R(:,:,1),pert] = qr(A(:,:,1),"econ");
% [m,n,~] = size(A);
% t = min(m,n);
% P = zeros(t,t);
% 
% %construct P by R(:,:,2) = Q(:,:,1)'*A(:,:,2)-P*R(:,:,1)
% B = Q(:,:,1)'*A(:,:,2)*pert;
% 
% 
% for step = 1:t-1
%     temp = B(step+1:end,step);
%     if step > 1
%         for i = 1:step-1
%             temp = temp - R(i,step,1)*P(step+1:end,i);
%         end
%     end
%     P(step+1:end,step) = temp/R(step,step,1);
%     P(step,step+1:end) = -P(step+1:end,step)';
% %     P(2:end,1) = B(2:end,1)/R(1,1,1);
% %     P(3:end,2) = (B(3:end,2)-R(1,2,1)*P(3:end,1))/R(2,2,1);
% %     P(4:end,3) = (B(4:end,3)-R(1,3,1)*P(4:end,1)-R(2,3,1)*P(4:end,2))/R(3,3,1);  
% end
% 
% %construct R(:,:,2),Q(:,:,2)
% R(:,:,2) = B-P*R(:,:,1);
% Q(:,:,2) = A(:,:,2)*pert/R(:,:,1)+ Q(:,:,1)*(P-B/R(:,:,1));
% 
% end
% 
% %norm(A(:,:,2)*pert-Q(:,:,1)*R(:,:,2)-Q(:,:,2)*R(:,:,1))