package dev.gpupregen.gpu.opencl;

import dev.gpupregen.noise.DensityOp;
import dev.gpupregen.noise.DensityProgram;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.HashMap;
import java.util.Map;

/**
 * Clean-room MIT dynamic compiler that lowers a compiled {@link DensityProgram} graph
 * into specialized OpenCL C kernel source code (structured SSA + on-demand noise/spline helpers),
 * eliminating the generic RPN interpreter loop and local stack array.
 */
public final class OpenClDynamicEmitter {

    private OpenClDynamicEmitter() {
    }

    public record EmittedKernel(String source, String sourceHash, boolean usesFp64) {
    }

    public static EmittedKernel emit(DensityProgram prog, boolean useFp64) {
        if (!prog.isPureGpuCompatible()) {
            throw new IllegalArgumentException("DensityProgram contains unsupported fallback nodes");
        }
        int[] opcodes = prog.getOpcodes();
        int[] operands = prog.getOperands();

        boolean needsNormalNoise = false;
        boolean needsBlendedNoise = false;
        boolean needsSpline = false;
        boolean needsEndIslands = false;
        int maxVarIdx = -1;

        for (int i = 0; i < opcodes.length; i++) {
            int op = opcodes[i];
            switch (op) {
                case DensityOp.OP_NOISE_3D,
                     DensityOp.OP_SHIFT_A,
                     DensityOp.OP_SHIFT_B,
                     DensityOp.OP_SHIFT,
                     DensityOp.OP_SHIFTED_NOISE,
                     DensityOp.OP_WEIRD_SCALED_T1,
                     DensityOp.OP_WEIRD_SCALED_T2 -> needsNormalNoise = true;
                case DensityOp.OP_BLENDED_NOISE -> needsBlendedNoise = true;
                case DensityOp.OP_SPLINE_EVAL -> needsSpline = true;
                case DensityOp.OP_END_ISLANDS -> needsEndIslands = true;
                case DensityOp.OP_STORE_VAR -> maxVarIdx = Math.max(maxVarIdx, operands[i]);
                default -> {
                }
            }
        }

        StringBuilder sb = new StringBuilder(8192);
        emitHeader(sb, useFp64);
        if (needsNormalNoise || needsBlendedNoise) {
            emitImprovedNoiseHelper(sb, useFp64);
        }
        if (needsNormalNoise) {
            emitNormalNoiseHelper(sb, useFp64);
        }
        if (needsBlendedNoise) {
            emitBlendedNoiseHelper(sb, useFp64);
        }
        if (needsSpline) {
            emitSplineHelper(sb);
        }
        if (needsEndIslands) {
            emitEndIslandsHelper(sb);
        }

        emitKernelSignature(sb);
        emitStructuredBody(sb, prog, maxVarIdx);
        sb.append("}\n");

        String source = sb.toString();
        String hash = sha256Hex(source);
        return new EmittedKernel(source, hash, useFp64);
    }

    private static void emitHeader(StringBuilder sb, boolean useFp64) {
        sb.append("// Dynamically emitted OpenCL C kernel by GPU Pregenerator (MIT)\n");
        if (useFp64) {
            sb.append("#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n");
            sb.append("typedef double scalar_t;\n");
            sb.append("#define SC(x) ((double)(x))\n\n");
        } else {
            sb.append("typedef float scalar_t;\n");
            sb.append("#define SC(x) ((float)(x))\n\n");
        }
        sb.append("inline scalar_t wrap_coord(double v) {\n");
        sb.append("    return (scalar_t)(v - floor(v / 33554432.0 + 0.5) * 33554432.0);\n");
        sb.append("}\n\n");
    }

    private static void emitImprovedNoiseHelper(StringBuilder sb, boolean useFp64) {
        sb.append("inline scalar_t grad_dot(int hash, scalar_t x, scalar_t y, scalar_t z) {\n");
        sb.append("    switch (hash & 15) {\n");
        sb.append("        case 0: case 12: return x + y;\n");
        sb.append("        case 1: case 14: return -x + y;\n");
        sb.append("        case 2: return x - y;\n");
        sb.append("        case 3: return -x - y;\n");
        sb.append("        case 4: return x + z;\n");
        sb.append("        case 5: return -x + z;\n");
        sb.append("        case 6: return x - z;\n");
        sb.append("        case 7: return -x - z;\n");
        sb.append("        case 8: return y + z;\n");
        sb.append("        case 9: case 13: return -y + z;\n");
        sb.append("        case 10: return y - z;\n");
        sb.append("        default: return -y - z;\n");
        sb.append("    }\n");
        sb.append("}\n\n");

        sb.append("static scalar_t sample_improved(__global const uchar* perms, int permOffset,\n");
        sb.append("        scalar_t x, scalar_t y, scalar_t z, scalar_t yScale, scalar_t yMax) {\n");
        sb.append("    scalar_t fx0 = floor(x);\n");
        sb.append("    scalar_t fy0 = floor(y);\n");
        sb.append("    scalar_t fz0 = floor(z);\n");
        sb.append("    int ix = (int)fx0;\n");
        sb.append("    int iy = (int)fy0;\n");
        sb.append("    int iz = (int)fz0;\n");
        sb.append("    scalar_t fx = x - fx0;\n");
        sb.append("    scalar_t fy = y - fy0;\n");
        sb.append("    scalar_t fz = z - fz0;\n");
        sb.append("    scalar_t fyEff;\n");
        sb.append("    if (yScale != SC(0.0)) {\n");
        sb.append("        scalar_t clampY = (yMax >= SC(0.0) && yMax < fy) ? yMax : fy;\n");
        sb.append("        fyEff = fy - floor(clampY / yScale + SC(1.0e-7)) * yScale;\n");
        sb.append("    } else {\n");
        sb.append("        fyEff = fy;\n");
        sb.append("    }\n");
        sb.append("    scalar_t u = fx * fx * fx * (fx * (fx * SC(6.0) - SC(15.0)) + SC(10.0));\n");
        sb.append("    scalar_t v = fy * fy * fy * (fy * (fy * SC(6.0) - SC(15.0)) + SC(10.0));\n");
        sb.append("    scalar_t w = fz * fz * fz * (fz * (fz * SC(6.0) - SC(15.0)) + SC(10.0));\n");
        sb.append("    int a = (int)perms[permOffset + (ix & 255)] + iy;\n");
        sb.append("    int aa = (int)perms[permOffset + (a & 255)] + iz;\n");
        sb.append("    int ab = (int)perms[permOffset + ((a + 1) & 255)] + iz;\n");
        sb.append("    int b = (int)perms[permOffset + ((ix + 1) & 255)] + iy;\n");
        sb.append("    int ba = (int)perms[permOffset + (b & 255)] + iz;\n");
        sb.append("    int bb = (int)perms[permOffset + ((b + 1) & 255)] + iz;\n");
        sb.append("    scalar_t g000 = grad_dot((int)perms[permOffset + (aa & 255)], fx, fyEff, fz);\n");
        sb.append("    scalar_t g100 = grad_dot((int)perms[permOffset + (ba & 255)], fx - SC(1.0), fyEff, fz);\n");
        sb.append("    scalar_t g010 = grad_dot((int)perms[permOffset + (ab & 255)], fx, fyEff - SC(1.0), fz);\n");
        sb.append("    scalar_t g110 = grad_dot((int)perms[permOffset + (bb & 255)], fx - SC(1.0), fyEff - SC(1.0), fz);\n");
        sb.append("    scalar_t g001 = grad_dot((int)perms[permOffset + ((aa + 1) & 255)], fx, fyEff, fz - SC(1.0));\n");
        sb.append("    scalar_t g101 = grad_dot((int)perms[permOffset + ((ba + 1) & 255)], fx - SC(1.0), fyEff, fz - SC(1.0));\n");
        sb.append("    scalar_t g011 = grad_dot((int)perms[permOffset + ((ab + 1) & 255)], fx, fyEff - SC(1.0), fz - SC(1.0));\n");
        sb.append("    scalar_t g111 = grad_dot((int)perms[permOffset + ((bb + 1) & 255)], fx - SC(1.0), fyEff - SC(1.0), fz - SC(1.0));\n");
        sb.append("    scalar_t x00 = g000 + u * (g100 - g000);\n");
        sb.append("    scalar_t x10 = g010 + u * (g110 - g010);\n");
        sb.append("    scalar_t x01 = g001 + u * (g101 - g001);\n");
        sb.append("    scalar_t x11 = g011 + u * (g111 - g011);\n");
        sb.append("    scalar_t y0 = x00 + v * (x10 - x00);\n");
        sb.append("    scalar_t y1 = x01 + v * (x11 - x01);\n");
        sb.append("    return y0 + w * (y1 - y0);\n");
        sb.append("}\n\n");
    }

    private static void emitNormalNoiseHelper(StringBuilder sb, boolean useFp64) {
        sb.append("static scalar_t eval_normal_noise(\n");
        sb.append("        __global const int* noiseEntries, __global const double* noiseScalars,\n");
        sb.append("        __global const uchar* perms, __global const double* octaveParams,\n");
        sb.append("        int slotIdx, double bx, double by, double bz, scalar_t sx, scalar_t sy, scalar_t sz, int applyScale) {\n");
        sb.append("    int eBase = slotIdx * 4;\n");
        sb.append("    int octStart = noiseEntries[eBase];\n");
        sb.append("    int octCount = noiseEntries[eBase + 1];\n");
        sb.append("    int sIdx = noiseEntries[eBase + 2];\n");
        sb.append("    scalar_t valFactor = (scalar_t)noiseScalars[sIdx];\n");
        sb.append("    double xzScale = applyScale ? noiseScalars[sIdx + 1] : 1.0;\n");
        sb.append("    double yScale = applyScale ? noiseScalars[sIdx + 2] : 1.0;\n");
        sb.append("    double px = bx * xzScale + (double)sx;\n");
        sb.append("    double py = by * yScale + (double)sy;\n");
        sb.append("    double pz = bz * xzScale + (double)sz;\n");
        sb.append("    scalar_t sum = SC(0.0);\n");
        sb.append("    for (int i = 0; i < octCount; i++) {\n");
        sb.append("        int oct = octStart + i;\n");
        sb.append("        int pBase = oct * 5;\n");
        sb.append("        double inF = octaveParams[pBase + 3];\n");
        sb.append("        scalar_t ampF = (scalar_t)octaveParams[pBase + 4];\n");
        sb.append("        if (ampF != SC(0.0)) {\n");
        sb.append("            scalar_t wx = wrap_coord(px * inF) + (scalar_t)octaveParams[pBase];\n");
        sb.append("            scalar_t wy = wrap_coord(py * inF) + (scalar_t)octaveParams[pBase + 1];\n");
        sb.append("            scalar_t wz = wrap_coord(pz * inF) + (scalar_t)octaveParams[pBase + 2];\n");
        sb.append("            sum += ampF * sample_improved(perms, oct * 256, wx, wy, wz, SC(0.0), SC(0.0));\n");
        sb.append("        }\n");
        sb.append("    }\n");
        sb.append("    return sum * valFactor;\n");
        sb.append("}\n\n");
    }

    private static void emitBlendedNoiseHelper(StringBuilder sb, boolean useFp64) {
        sb.append("static scalar_t eval_blended_noise(\n");
        sb.append("        __global const int* noiseEntries, __global const double* noiseScalars,\n");
        sb.append("        __global const uchar* perms, __global const double* octaveParams,\n");
        sb.append("        int slotIdx, int bx, int by, int bz) {\n");
        sb.append("    int eBase = slotIdx * 4;\n");
        sb.append("    int octStart = noiseEntries[eBase];\n");
        sb.append("    int sIdx = noiseEntries[eBase + 2];\n");
        sb.append("    double xzMult = noiseScalars[sIdx];\n");
        sb.append("    double yMult = noiseScalars[sIdx + 1];\n");
        sb.append("    double xzFactor = noiseScalars[sIdx + 2];\n");
        sb.append("    double yFactor = noiseScalars[sIdx + 3];\n");
        sb.append("    double smearMult = noiseScalars[sIdx + 4];\n");
        sb.append("    double d3 = ((double)bx * xzMult) / xzFactor;\n");
        sb.append("    double d4 = ((double)by * yMult) / yFactor;\n");
        sb.append("    double d5 = ((double)bz * xzMult) / xzFactor;\n");
        sb.append("    double d7 = (yMult * smearMult) / yFactor;\n");
        sb.append("    scalar_t mainVal = SC(0.0);\n");
        sb.append("    double sf = 1.0;\n");
        sb.append("    for (int i = 0; i < 8; i++) {\n");
        sb.append("        int oct = octStart + i;\n");
        sb.append("        int pBase = oct * 5;\n");
        sb.append("        if (octaveParams[pBase + 3] != 0.0) {\n");
        sb.append("            mainVal += sample_improved(perms, oct * 256,\n");
        sb.append("                wrap_coord(d3 * sf) + (scalar_t)octaveParams[pBase],\n");
        sb.append("                wrap_coord(d4 * sf) + (scalar_t)octaveParams[pBase + 1],\n");
        sb.append("                wrap_coord(d5 * sf) + (scalar_t)octaveParams[pBase + 2],\n");
        sb.append("                (scalar_t)(d7 * sf), (scalar_t)(d4 * sf)) / (scalar_t)sf;\n");
        sb.append("        }\n");
        sb.append("        sf *= 0.5;\n");
        sb.append("    }\n");
        sb.append("    scalar_t blend = (mainVal / SC(10.0) + SC(1.0)) * SC(0.5);\n");
        sb.append("    scalar_t minVal = SC(0.0);\n");
        sb.append("    scalar_t maxVal = SC(0.0);\n");
        sb.append("    sf = 1.0;\n");
        sb.append("    for (int i = 0; i < 16; i++) {\n");
        sb.append("        if (blend < SC(1.0)) {\n");
        sb.append("            int oct = octStart + 8 + i;\n");
        sb.append("            int pBase = oct * 5;\n");
        sb.append("            if (octaveParams[pBase + 3] != 0.0) {\n");
        sb.append("                minVal += sample_improved(perms, oct * 256,\n");
        sb.append("                    wrap_coord((double)bx * xzMult * sf) + (scalar_t)octaveParams[pBase],\n");
        sb.append("                    wrap_coord((double)by * yMult * sf) + (scalar_t)octaveParams[pBase + 1],\n");
        sb.append("                    wrap_coord((double)bz * xzMult * sf) + (scalar_t)octaveParams[pBase + 2],\n");
        sb.append("                    (scalar_t)(yMult * smearMult * sf), (scalar_t)((double)by * yMult * sf)) / (scalar_t)sf;\n");
        sb.append("            }\n");
        sb.append("        }\n");
        sb.append("        if (blend > SC(0.0)) {\n");
        sb.append("            int oct = octStart + 24 + i;\n");
        sb.append("            int pBase = oct * 5;\n");
        sb.append("            if (octaveParams[pBase + 3] != 0.0) {\n");
        sb.append("                maxVal += sample_improved(perms, oct * 256,\n");
        sb.append("                    wrap_coord((double)bx * xzMult * sf) + (scalar_t)octaveParams[pBase],\n");
        sb.append("                    wrap_coord((double)by * yMult * sf) + (scalar_t)octaveParams[pBase + 1],\n");
        sb.append("                    wrap_coord((double)bz * xzMult * sf) + (scalar_t)octaveParams[pBase + 2],\n");
        sb.append("                    (scalar_t)(yMult * smearMult * sf), (scalar_t)((double)by * yMult * sf)) / (scalar_t)sf;\n");
        sb.append("            }\n");
        sb.append("        }\n");
        sb.append("        sf *= 0.5;\n");
        sb.append("    }\n");
        sb.append("    scalar_t a = minVal / SC(512.0);\n");
        sb.append("    scalar_t b = maxVal / SC(512.0);\n");
        sb.append("    if (blend <= SC(0.0)) return a / SC(128.0);\n");
        sb.append("    if (blend >= SC(1.0)) return b / SC(128.0);\n");
        sb.append("    return (a + blend * (b - a)) / SC(128.0);\n");
        sb.append("}\n\n");
    }

    private static void emitSplineHelper(StringBuilder sb) {
        // Iterative explicit-stack spline evaluator (OpenCL C prohibits recursion).
        sb.append("static float eval_spline(\n");
        sb.append("        __global const int* splineNodes, __global const float* splineFloats,\n");
        sb.append("        __global const int* splineChildren, const scalar_t* vars, int rootRef) {\n");
        sb.append("    if (rootRef < 0) return splineFloats[-(rootRef + 1)];\n");
        sb.append("    int refStack[32];\n");
        sb.append("    int stateStack[32];\n");
        sb.append("    float val0Stack[32];\n");
        sb.append("    float locStack[32];\n");
        sb.append("    int idxStack[32];\n");
        sb.append("    int sp = 0;\n");
        sb.append("    refStack[0] = rootRef;\n");
        sb.append("    stateStack[0] = 0;\n");
        sb.append("    float retVal = 0.0f;\n");
        sb.append("    while (sp >= 0) {\n");
        sb.append("        int ref = refStack[sp];\n");
        sb.append("        if (ref < 0) { retVal = splineFloats[-(ref + 1)]; sp--; continue; }\n");
        sb.append("        int base = ref * 4;\n");
        sb.append("        int varIdx = splineNodes[base];\n");
        sb.append("        int count = splineNodes[base + 1];\n");
        sb.append("        int fOff = splineNodes[base + 2];\n");
        sb.append("        int cOff = splineNodes[base + 3];\n");
        sb.append("        float c = (float)vars[varIdx];\n");
        sb.append("        int st = stateStack[sp];\n");
        sb.append("        if (st == 0) {\n");
        sb.append("            int i = -1;\n");
        sb.append("            for (int k = 0; k < count; k++) { if (c < splineFloats[fOff + k]) break; i = k; }\n");
        sb.append("            idxStack[sp] = i;\n");
        sb.append("            if (i < 0) {\n");
        sb.append("                stateStack[sp] = 3;\n");
        sb.append("                sp++; refStack[sp] = splineChildren[cOff]; stateStack[sp] = 0;\n");
        sb.append("            } else if (i == count - 1) {\n");
        sb.append("                stateStack[sp] = 4;\n");
        sb.append("                sp++; refStack[sp] = splineChildren[cOff + i]; stateStack[sp] = 0;\n");
        sb.append("            } else {\n");
        sb.append("                stateStack[sp] = 1;\n");
        sb.append("                sp++; refStack[sp] = splineChildren[cOff + i]; stateStack[sp] = 0;\n");
        sb.append("            }\n");
        sb.append("        } else if (st == 1) {\n");
        sb.append("            val0Stack[sp] = retVal;\n");
        sb.append("            stateStack[sp] = 2;\n");
        sb.append("            int i = idxStack[sp];\n");
        sb.append("            sp++; refStack[sp] = splineChildren[cOff + i + 1]; stateStack[sp] = 0;\n");
        sb.append("        } else if (st == 2) {\n");
        sb.append("            int i = idxStack[sp];\n");
        sb.append("            float v0 = val0Stack[sp];\n");
        sb.append("            float v1 = retVal;\n");
        sb.append("            float loc0 = splineFloats[fOff + i];\n");
        sb.append("            float loc1 = splineFloats[fOff + i + 1];\n");
        sb.append("            float dt = loc1 - loc0;\n");
        sb.append("            float t = (c - loc0) / dt;\n");
        sb.append("            float d0 = splineFloats[fOff + count + i];\n");
        sb.append("            float d1 = splineFloats[fOff + count + i + 1];\n");
        sb.append("            float a = d0 * dt - (v1 - v0);\n");
        sb.append("            float b = -d1 * dt + (v1 - v0);\n");
        sb.append("            retVal = (1.0f - t) * v0 + t * v1 + t * (1.0f - t) * ((1.0f - t) * a + t * b);\n");
        sb.append("            sp--;\n");
        sb.append("        } else if (st == 3) {\n");
        sb.append("            float deriv = splineFloats[fOff + count];\n");
        sb.append("            retVal = (deriv == 0.0f) ? retVal : retVal + deriv * (c - splineFloats[fOff]);\n");
        sb.append("            sp--;\n");
        sb.append("        } else {\n");
        sb.append("            int i = idxStack[sp];\n");
        sb.append("            float deriv = splineFloats[fOff + count + i];\n");
        sb.append("            retVal = (deriv == 0.0f) ? retVal : retVal + deriv * (c - splineFloats[fOff + i]);\n");
        sb.append("            sp--;\n");
        sb.append("        }\n");
        sb.append("    }\n");
        sb.append("    return retVal;\n");
        sb.append("}\n\n");
    }

    private static void emitEndIslandsHelper(StringBuilder sb) {
        sb.append("inline double simplex_corner(int gi, double x, double y) {\n");
        sb.append("    double t = 0.5 - x * x - y * y;\n");
        sb.append("    if (t < 0.0) return 0.0;\n");
        sb.append("    t *= t;\n");
        sb.append("    double dot;\n");
        sb.append("    switch (gi) {\n");
        sb.append("        case 0: case 4: dot = x + y; break;\n");
        sb.append("        case 1: case 5: dot = -x + y; break;\n");
        sb.append("        case 2: case 6: dot = x - y; break;\n");
        sb.append("        case 3: case 7: dot = -x - y; break;\n");
        sb.append("        case 8: dot = x; break;\n");
        sb.append("        case 9: dot = -x; break;\n");
        sb.append("        case 10: dot = y; break;\n");
        sb.append("        default: dot = -y; break;\n");
        sb.append("    }\n");
        sb.append("    return t * t * dot;\n");
        sb.append("}\n\n");
        sb.append("inline double simplex_2d(__global const uchar* perms, int permOffset, double x, double y) {\n");
        sb.append("    double f2 = 0.5 * (sqrt(3.0) - 1.0);\n");
        sb.append("    double g2 = (3.0 - sqrt(3.0)) / 6.0;\n");
        sb.append("    double s = (x + y) * f2;\n");
        sb.append("    int i = (int)floor(x + s);\n");
        sb.append("    int j = (int)floor(y + s);\n");
        sb.append("    double t = (double)(i + j) * g2;\n");
        sb.append("    double x0 = x - ((double)i - t);\n");
        sb.append("    double y0 = y - ((double)j - t);\n");
        sb.append("    int i1 = x0 > y0 ? 1 : 0;\n");
        sb.append("    int j1 = 1 - i1;\n");
        sb.append("    double x1 = x0 - (double)i1 + g2;\n");
        sb.append("    double y1 = y0 - (double)j1 + g2;\n");
        sb.append("    double x2 = x0 - 1.0 + 2.0 * g2;\n");
        sb.append("    double y2 = y0 - 1.0 + 2.0 * g2;\n");
        sb.append("    int ii = i & 255;\n");
        sb.append("    int jj = j & 255;\n");
        sb.append("    int gi0 = (int)perms[permOffset + ((ii + (int)perms[permOffset + jj]) & 255)] % 12;\n");
        sb.append("    int gi1 = (int)perms[permOffset + ((ii + i1 + (int)perms[permOffset + ((jj + j1) & 255)]) & 255)] % 12;\n");
        sb.append("    int gi2 = (int)perms[permOffset + ((ii + 1 + (int)perms[permOffset + ((jj + 1) & 255)]) & 255)] % 12;\n");
        sb.append("    return 70.0 * (simplex_corner(gi0, x0, y0) + simplex_corner(gi1, x1, y1) + simplex_corner(gi2, x2, y2));\n");
        sb.append("}\n\n");
        sb.append("static scalar_t eval_end_islands(__global const uchar* perms, int permSlot, int x, int z) {\n");
        sb.append("    int qx = x >> 3;\n");
        sb.append("    int qz = z >> 3;\n");
        sb.append("    int cx = qx / 2;\n");
        sb.append("    int cz = qz / 2;\n");
        sb.append("    int rx = qx % 2;\n");
        sb.append("    int rz = qz % 2;\n");
        sb.append("    int permOffset = permSlot * 256;\n");
        sb.append("    float f = 100.0f - sqrt((float)qx * (float)qx + (float)qz * (float)qz) * 8.0f;\n");
        sb.append("    f = fmax(-100.0f, fmin(80.0f, f));\n");
        sb.append("    for (int dx = -12; dx <= 12; dx++) {\n");
        sb.append("        for (int dz = -12; dz <= 12; dz++) {\n");
        sb.append("            long ix = (long)cx + dx;\n");
        sb.append("            long iz = (long)cz + dz;\n");
        sb.append("            if (ix * ix + iz * iz > 4096L && simplex_2d(perms, permOffset, (double)ix, (double)iz) < -0.9) {\n");
        sb.append("                float g = fmod(fabs((float)ix) * 3439.0f + fabs((float)iz) * 147.0f, 13.0f) + 9.0f;\n");
        sb.append("                float ox = (float)(rx - dx * 2);\n");
        sb.append("                float oz = (float)(rz - dz * 2);\n");
        sb.append("                float h = 100.0f - sqrt(ox * ox + oz * oz) * g;\n");
        sb.append("                h = fmax(-100.0f, fmin(80.0f, h));\n");
        sb.append("                f = fmax(f, h);\n");
        sb.append("            }\n");
        sb.append("        }\n");
        sb.append("    }\n");
        sb.append("    return (scalar_t)(((double)f - 8.0) / 128.0);\n");
        sb.append("}\n\n");
    }

    private static void emitKernelSignature(StringBuilder sb) {
        sb.append("__kernel void evaluateDensity(\n");
        sb.append("    const int chunkCount,\n");
        sb.append("    const int minY,\n");
        sb.append("    const int cellW,\n");
        sb.append("    const int cellH,\n");
        sb.append("    const int cellCountY,\n");
        sb.append("    __global const int* chunkXZ,\n");
        sb.append("    __global const int* noiseEntries,\n");
        sb.append("    __global const double* noiseScalars,\n");
        sb.append("    __global const uchar* permTables,\n");
        sb.append("    __global const double* octaveParams,\n");
        sb.append("    __global const int* splineNodes,\n");
        sb.append("    __global const float* splineFloats,\n");
        sb.append("    __global const int* splineChildren,\n");
        sb.append("    __global float* outDensities\n");
        sb.append(") {\n");
        sb.append("    int gid = get_global_id(0);\n");
        sb.append("    int pointsPerChunk = 25 * cellCountY;\n");
        sb.append("    int totalPoints = chunkCount * pointsPerChunk;\n");
        sb.append("    if (gid >= totalPoints) return;\n");
        sb.append("    int chunkIdx = gid / pointsPerChunk;\n");
        sb.append("    int localIdx = gid - chunkIdx * pointsPerChunk;\n");
        sb.append("    int cellCol = localIdx / cellCountY;\n");
        sb.append("    int cellY = localIdx - cellCol * cellCountY;\n");
        sb.append("    int cellZ = cellCol / 5;\n");
        sb.append("    int cellX = cellCol - cellZ * 5;\n");
        sb.append("    int bx = (chunkXZ[chunkIdx * 2] << 4) + cellX * cellW;\n");
        sb.append("    int by = minY + cellY * cellH;\n");
        sb.append("    int bz = (chunkXZ[chunkIdx * 2 + 1] << 4) + cellZ * cellW;\n");
    }

    private record BranchFrame(int falseTarget, int endTarget, String resultVar, Deque<String> savedStack) {
    }

    private static void emitStructuredBody(StringBuilder sb, DensityProgram prog, int maxVarIdx) {
        int[] opcodes = prog.getOpcodes();
        int[] operands = prog.getOperands();
        double[] constants = prog.getConstants();
        double[] clampBounds = prog.getClampBounds();
        int[] gradYBounds = prog.getGradientYBounds();
        double[] gradValues = prog.getGradientValues();
        double[] rangeBounds = prog.getRangeBounds();

        if (maxVarIdx >= 0) {
            sb.append("    scalar_t vars[").append(maxVarIdx + 1).append("];\n");
        }

        // Track OP_JUMP targets to close structured if/else blocks cleanly
        Map<Integer, Integer> jumpEndTargets = new HashMap<>();
        for (int i = 0; i < opcodes.length; i++) {
            if (opcodes[i] == DensityOp.OP_JUMP) {
                jumpEndTargets.put(i, operands[i]);
            }
        }

        Deque<String> stack = new ArrayDeque<>();
        Deque<BranchFrame> branches = new ArrayDeque<>();
        int tmpId = 0;
        String indent = "    ";

        for (int pc = 0; pc < opcodes.length; pc++) {
            // Check if we reached falseTarget or endTarget of an active structured branch
            while (!branches.isEmpty()) {
                BranchFrame top = branches.peek();
                if (pc == top.falseTarget && top.endTarget >= 0) {
                    String trueRes = stack.pop();
                    sb.append(indent).append(top.resultVar).append(" = ").append(trueRes).append(";\n");
                    indent = indent.substring(4);
                    sb.append(indent).append("} else {\n");
                    indent = indent + "    ";
                    stack = new ArrayDeque<>(top.savedStack);
                    break;
                } else if (pc == top.endTarget) {
                    String falseRes = stack.pop();
                    sb.append(indent).append(top.resultVar).append(" = ").append(falseRes).append(";\n");
                    indent = indent.substring(4);
                    sb.append(indent).append("}\n");
                    branches.pop();
                    stack = new ArrayDeque<>(top.savedStack);
                    stack.push(top.resultVar);
                } else {
                    break;
                }
            }

            int op = opcodes[pc];
            int arg = operands[pc];

            switch (op) {
                case DensityOp.OP_PUSH_CONST -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = SC(")
                            .append(Double.toString(constants[arg])).append(");\n");
                    stack.push(v);
                }
                case DensityOp.OP_PUSH_Y_GRADIENT -> {
                    int yBase = arg * 2;
                    int fromY = gradYBounds[yBase];
                    int toY = gradYBounds[yBase + 1];
                    double fromVal = gradValues[yBase];
                    double toVal = gradValues[yBase + 1];
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(";\n");
                    sb.append(indent).append("if (by <= ").append(fromY).append(") ").append(v)
                            .append(" = SC(").append(fromVal).append(");\n");
                    sb.append(indent).append("else if (by >= ").append(toY).append(") ").append(v)
                            .append(" = SC(").append(toVal).append(");\n");
                    sb.append(indent).append("else ").append(v).append(" = SC(").append(fromVal)
                            .append(") + ((scalar_t)(by - ").append(fromY).append(") / SC(")
                            .append((double) (toY - fromY)).append(")) * SC(").append(toVal - fromVal).append(");\n");
                    stack.push(v);
                }
                case DensityOp.OP_ADD -> {
                    String b = stack.pop();
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(a).append(" + ").append(b).append(";\n");
                    stack.push(v);
                }
                case DensityOp.OP_MUL -> {
                    String b = stack.pop();
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(a).append(" * ").append(b).append(";\n");
                    stack.push(v);
                }
                case DensityOp.OP_MIN -> {
                    String b = stack.pop();
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = fmin(").append(a).append(", ").append(b).append(");\n");
                    stack.push(v);
                }
                case DensityOp.OP_MAX -> {
                    String b = stack.pop();
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = fmax(").append(a).append(", ").append(b).append(");\n");
                    stack.push(v);
                }
                case DensityOp.OP_ABS -> {
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = fabs(").append(a).append(");\n");
                    stack.push(v);
                }
                case DensityOp.OP_SQUARE -> {
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(a).append(" * ").append(a).append(";\n");
                    stack.push(v);
                }
                case DensityOp.OP_CUBE -> {
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(a).append(" * ").append(a).append(" * ").append(a).append(";\n");
                    stack.push(v);
                }
                case DensityOp.OP_HALF_NEGATIVE -> {
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(a)
                            .append(" > SC(0.0) ? ").append(a).append(" : ").append(a).append(" * SC(0.5);\n");
                    stack.push(v);
                }
                case DensityOp.OP_QUARTER_NEGATIVE -> {
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(a)
                            .append(" > SC(0.0) ? ").append(a).append(" : ").append(a).append(" * SC(0.25);\n");
                    stack.push(v);
                }
                case DensityOp.OP_SQUEEZE -> {
                    String a = stack.pop();
                    String c = "t" + (tmpId++);
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(c).append(" = fmax(SC(-1.0), fmin(SC(1.0), ").append(a).append("));\n");
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(c)
                            .append(" * SC(0.5) - (").append(c).append(" * ").append(c).append(" * ").append(c).append(") / SC(24.0);\n");
                    stack.push(v);
                }
                case DensityOp.OP_CLAMP -> {
                    int bBase = arg * 2;
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = fmax(SC(")
                            .append(clampBounds[bBase]).append("), fmin(SC(").append(clampBounds[bBase + 1])
                            .append("), ").append(a).append("));\n");
                    stack.push(v);
                }
                case DensityOp.OP_BLEND_ALPHA -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = SC(1.0);\n");
                    stack.push(v);
                }
                case DensityOp.OP_BLEND_OFFSET -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = SC(0.0);\n");
                    stack.push(v);
                }
                case DensityOp.OP_RECIPROCAL -> {
                    String a = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v).append(" = SC(1.0) / ").append(a).append(";\n");
                    stack.push(v);
                }
                case DensityOp.OP_NOISE_3D -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bx, (double)by, (double)bz, SC(0.0), SC(0.0), SC(0.0), 1);\n");
                    stack.push(v);
                }
                case DensityOp.OP_SHIFT_A -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bx, 0.0, (double)bz, SC(0.0), SC(0.0), SC(0.0), 1) * SC(4.0);\n");
                    stack.push(v);
                }
                case DensityOp.OP_SHIFT_B -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bz, (double)bx, 0.0, SC(0.0), SC(0.0), SC(0.0), 1) * SC(4.0);\n");
                    stack.push(v);
                }
                case DensityOp.OP_SHIFT -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bx, (double)by, (double)bz, SC(0.0), SC(0.0), SC(0.0), 1) * SC(4.0);\n");
                    stack.push(v);
                }
                case DensityOp.OP_SHIFTED_NOISE -> {
                    String sz = stack.pop();
                    String sy = stack.pop();
                    String sx = stack.pop();
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bx, (double)by, (double)bz, ")
                            .append(sx).append(", ").append(sy).append(", ").append(sz).append(", 1);\n");
                    stack.push(v);
                }
                case DensityOp.OP_WEIRD_SCALED_T1 -> {
                    String inp = stack.pop();
                    String r = "t" + (tmpId++);
                    String inv = "t" + (tmpId++);
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(r).append(" = ").append(inp)
                            .append(" < SC(-0.5) ? SC(0.75) : (").append(inp).append(" < SC(0.0) ? SC(1.0) : (")
                            .append(inp).append(" < SC(0.5) ? SC(1.5) : SC(2.0)));\n");
                    sb.append(indent).append("scalar_t ").append(inv).append(" = SC(1.0) / ").append(r).append(";\n");
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(r)
                            .append(" * fabs(eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bx * (double)").append(inv)
                            .append(", (double)by * (double)").append(inv)
                            .append(", (double)bz * (double)").append(inv).append(", SC(0.0), SC(0.0), SC(0.0), 0));\n");
                    stack.push(v);
                }
                case DensityOp.OP_WEIRD_SCALED_T2 -> {
                    String inp = stack.pop();
                    String r = "t" + (tmpId++);
                    String inv = "t" + (tmpId++);
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(r).append(" = ").append(inp)
                            .append(" < SC(-0.75) ? SC(0.5) : (").append(inp).append(" < SC(-0.5) ? SC(0.75) : (")
                            .append(inp).append(" < SC(0.5) ? SC(1.0) : (").append(inp)
                            .append(" < SC(0.75) ? SC(2.0) : SC(3.0))));\n");
                    sb.append(indent).append("scalar_t ").append(inv).append(" = SC(1.0) / ").append(r).append(";\n");
                    sb.append(indent).append("scalar_t ").append(v).append(" = ").append(r)
                            .append(" * fabs(eval_normal_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", (double)bx * (double)").append(inv)
                            .append(", (double)by * (double)").append(inv)
                            .append(", (double)bz * (double)").append(inv).append(", SC(0.0), SC(0.0), SC(0.0), 0));\n");
                    stack.push(v);
                }
                case DensityOp.OP_STORE_VAR -> {
                    String val = stack.pop();
                    sb.append(indent).append("vars[").append(arg).append("] = ").append(val).append(";\n");
                }
                case DensityOp.OP_SPLINE_EVAL -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = (scalar_t)eval_spline(splineNodes, splineFloats, splineChildren, vars, ")
                            .append(arg).append(");\n");
                    stack.push(v);
                }
                case DensityOp.OP_BLENDED_NOISE -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_blended_noise(noiseEntries, noiseScalars, permTables, octaveParams, ")
                            .append(arg).append(", bx, by, bz);\n");
                    stack.push(v);
                }
                case DensityOp.OP_END_ISLANDS -> {
                    String v = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(v)
                            .append(" = eval_end_islands(permTables, ").append(arg).append(", bx, bz);\n");
                    stack.push(v);
                }
                case DensityOp.OP_RANGE_CHECK -> {
                    int rangeIdx = arg & 0xFFFF;
                    int falseTarget = (arg >>> 16) & 0xFFFF;
                    int jumpPc = falseTarget - 1;
                    int endTarget = jumpEndTargets.getOrDefault(jumpPc, -1);
                    String inp = stack.pop();
                    String resVar = "t" + (tmpId++);
                    sb.append(indent).append("scalar_t ").append(resVar).append(";\n");
                    sb.append(indent).append("if (").append(inp).append(" >= SC(")
                            .append(rangeBounds[rangeIdx * 2]).append(") && ").append(inp)
                            .append(" < SC(").append(rangeBounds[rangeIdx * 2 + 1]).append(")) {\n");
                    branches.push(new BranchFrame(falseTarget, endTarget, resVar, new ArrayDeque<>(stack)));
                    indent = indent + "    ";
                }
                case DensityOp.OP_JUMP -> {
                    // Handled structurally at pc == falseTarget / endTarget
                }
                case DensityOp.OP_LOAD_COLUMN_SLOT -> throw new IllegalStateException(
                        "Column-hoisted point programs need the two-kernel emitter (follow-up to ColumnHoistedProgram); "
                                + "pass the original DensityProgram to the GPU path");
                default -> throw new IllegalStateException("Unsupported DensityOp in OpenClDynamicEmitter: " + op);
            }
        }

        // Close any trailing branches whose target was opcodes.length
        while (!branches.isEmpty()) {
            BranchFrame top = branches.pop();
            String falseRes = stack.pop();
            sb.append(indent).append(top.resultVar).append(" = ").append(falseRes).append(";\n");
            indent = indent.substring(4);
            sb.append(indent).append("}\n");
            stack = new ArrayDeque<>(top.savedStack);
            stack.push(top.resultVar);
        }

        String result = stack.pop();
        sb.append("    outDensities[gid] = (float)").append(result).append(";\n");
    }

    public static String sha256Hex(String text) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(text.getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                hex.append(Character.forDigit((b >> 4) & 0xF, 16));
                hex.append(Character.forDigit(b & 0xF, 16));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
