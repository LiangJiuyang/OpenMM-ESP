#ifndef OPENMM_CUBIC_TABLES_H_
#define OPENMM_CUBIC_TABLES_H_

/* -------------------------------------------------------------------------- *
 *                                   OpenMM                                   *
 * -------------------------------------------------------------------------- *
 * This is part of the OpenMM molecular simulation toolkit.                   *
 * See https://openmm.org/development.                                        *
 *                                                                            *
 * This program is free software: you can redistribute it and/or modify       *
 * it under the terms of the GNU Lesser General Public License as published   *
 * by the Free Software Foundation, either version 3 of the License, or       *
 * (at your option) any later version.                                        *
 *                                                                            *
 * This program is distributed in the hope that it will be useful,            *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of             *
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the              *
 * GNU Lesser General Public License for more details.                        *
 *                                                                            *
 * You should have received a copy of the GNU Lesser General Public License   *
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.      *
 * -------------------------------------------------------------------------- */

#include "openmm/common/ComputeArray.h"
#include "openmm/common/ComputeContext.h"
#include "openmm/common/ComputeVectorTypes.h"
#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace OpenMM {

/**
 * The radial functions of the direct space interactions are tabulated at thousands of points for linear interpolation.
 * Together those tables are larger than the L1 cache of a GPU, so looking up values takes a large part of the time.  This
 * class represents the same functions by cubic polynomials on a small number of segments.  They are at least as accurate,
 * and all functions a kernel needs fit in the cache.  The coefficients that are used together are next to each other.
 * See evaluateCubics() in compactTiles.cu.
 */
class CubicTables {
public:
    /**
     * The number of segments between 0 and the cutoff.
     */
    static const int NumSegments = 128;
    /**
     * Add a function.
     *
     * @param numIntervals   the function is given at the distances i*cutoff/numIntervals
     * @param f              f(i) returns its value.  It is called for 0 <= i < numIntervals.  The functions end at the cutoff,
     *                       and a table may contain 0 there even if the limit is not exactly 0, so that point is not used.
     */
    void addFunction(int numIntervals, const std::function<double (int)>& f) {
        const int intervalsPerSegment = numIntervals/NumSegments;
        std::vector<mm_float4> function;
        for (int segment = 0; segment < NumSegments; segment++) {
            // Do a least squares fit to all points in the segment, using a coordinate that goes from 0 to 1.

            double a[4][5] = {};
            for (int i = 0; i <= intervalsPerSegment; i++) {
                const int index = segment*intervalsPerSegment+i;
                if (index == numIntervals)
                    continue;
                const double t = i/(double) intervalsPerSegment;
                const double terms[] = {1, t, t*t, t*t*t, f(index)};
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 5; k++)
                        a[j][k] += terms[j]*terms[k];
            }
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    if (k != j) {
                        const double scale = a[k][j]/a[j][j];
                        for (int m = j; m < 5; m++)
                            a[k][m] -= scale*a[j][m];
                    }
            function.push_back(mm_float4((float) (a[0][4]/a[0][0]), (float) (a[1][4]/a[1][1]), (float) (a[2][4]/a[2][2]), (float) (a[3][4]/a[3][3])));
        }
        coefficients.push_back(function);
    }
    int getNumFunctions() const {
        return coefficients.size();
    }
    /**
     * Create the array that contains the coefficients.  This must be called before the array is passed to a kernel.
     */
    void initialize(ComputeContext& cc, int numFunctions, const std::string& name) {
        array.initialize<mm_float4>(cc, numFunctions*NumSegments, name);
    }
    /**
     * Upload the coefficients of all functions that have been added.
     */
    void upload() {
        std::vector<mm_float4> values;
        for (int segment = 0; segment < NumSegments; segment++)
            for (const std::vector<mm_float4>& function : coefficients)
                values.push_back(function[segment]);
        array.upload(values);
    }
    ComputeArray& getArray() {
        return array;
    }
private:
    std::vector<std::vector<mm_float4> > coefficients;
    ComputeArray array;
};

} // namespace OpenMM

#endif /*OPENMM_CUBIC_TABLES_H_*/
