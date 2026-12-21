function [W,signs] = figure5_resample_design(n,B,seed)
% Reconstruct the two PCG64 streams used for the submitted statistics.
% State and odd increment below are the initial PCG64 states for seeds
% 20261113 (participant bootstrap) and 2 (two-sided sign flips).
if nargin<3, seed=20261113; end
switch seed
    case 20261113
        boot = pcg64(n*B,'a3c77fd53f3d8b1b2c67ad138378809c','46d7ec965a52d45877b8a49ea5965087');
    case 1
        boot = pcg64(n*B,'9c5b484bfedb756c2a6e7d6f320fbc7e','922af2da2645f895a19857b95740937b');
    otherwise
        error('Unsupported bootstrap stream.');
end
u = double(bitshift(boot,-11))/2^53;
W = zeros(B,n);
p = 1/n;
probability = zeros(1,n-1);
remaining_probability = 1;
for j = 1:n-1
    probability(j) = p/remaining_probability;
    remaining_probability = remaining_probability-p;
end
index = 0;
for b = 1:B
    remaining = n;
    for j = 1:n-1
        if remaining == 0, break; end
        pp = probability(j);
        small = min(pp,1-pp);
        q = 1-small;
        mass0 = exp(remaining*log(q));
        bound = min(remaining,remaining*small+10*sqrt(remaining*small*q+1));
        count = 0;
        index = index+1;
        value = u(index);
        mass = mass0;
        while value > mass
            count = count+1;
            if count > bound
                count = 0;
                mass = mass0;
                index = index+1;
                value = u(index);
            else
                value = value-mass;
                mass = (remaining-count+1)*small*mass/(count*q);
            end
        end
        if pp > .5, count = remaining-count; end
        W(b,j) = count;
        remaining = remaining-count;
    end
    W(b,n) = remaining;
end
raw = pcg64(ceil(n*B/2),'692416b3311ec79c2a21eb1bc4f483cc','5bae0a5743882ba5d1ad0f9f2cb8dbef');
bits = reshape([bitget(raw,32)';bitget(raw,64)'],[],1);
signs = 2*reshape(double(bits(1:n*B)),n,B)'-1;
end

function raw = pcg64(count,state,increment)
% Advance 128-bit state exactly with base-2^16 limbs. Double arithmetic
% holds every limb product and carry exactly. Doubling broadcasts one
% affine step across all states built so far.
factor = limbs('2360ed051fc65da44385df649fccf645');
increment = limbs(increment);
state = mul_add(limbs(state),factor,increment);
while size(state,1)<count
    use = min(size(state,1),count-size(state,1));
    state = [state;mul_add(state(1:use,:),factor,increment)]; %#ok<AGROW>
    increment = mul_add(increment,factor,increment);
    factor = mul_add(factor,factor,zeros(1,8));
end
low = pack(state(:,1:4));
high = pack(state(:,5:8));
x = bitxor(high,low);
rotation = double(bitshift(high,-58));
raw = bitor(bitshift(x,-rotation),bitshift(x,64-rotation));
end

function d = limbs(hex)
d = hex2dec(reshape(hex,4,[])')';
d = fliplr(d);
end

function out = mul_add(value,factor,increment)
out = zeros(size(value));
carry = zeros(size(value,1),1);
for k = 1:8
    total = value(:,1:k)*factor(k:-1:1)' + increment(k) + carry;
    carry = floor(total/65536);
    out(:,k) = total-carry*65536;
end
end

function value = pack(limbs16)
value = uint64(limbs16(:,1));
for j = 2:4
    value = bitor(value,bitshift(uint64(limbs16(:,j)),16*(j-1)));
end
end
