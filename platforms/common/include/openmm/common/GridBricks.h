#ifndef OPENMM_GRIDBRICKS_H_
#define OPENMM_GRIDBRICKS_H_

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
#include "openmm/common/ComputeKernel.h"
#include "openmm/common/ComputeProgram.h"
#include "openmm/common/windowsExportCommon.h"
#include <map>
#include <string>
#include <vector>

namespace OpenMM {

/**
 * This class manages the bricks into which the ESP kernels divide the reciprocal space grid for spreading and
 * interpolation.  Atoms are sorted by brick once per step.  All atoms of a brick are then processed together, with the
 * part of the grid they touch held in shared memory.  See gridBricks.cu for a description of the algorithm.
 *
 * To use it, a force creates a GridBricks, compiles gridBricks.cu together with its own spreading and interpolation
 * kernels and the defines returned by getDefines(), and passes the program to createKernels().
 */
class OPENMM_EXPORT_COMMON GridBricks {
public:
    /**
     * The layout of the grid to which sumBricks() writes.
     */
    enum GridType {
        /** A real density on a real grid. */
        RealGrid,
        /** A real density that is stored as the real part of a complex grid.  The imaginary part is set to 0. */
        RealPartOfComplexGrid,
        /** Two real densities that form the real and imaginary part of a complex grid. */
        ComplexGrid
    };
    /**
     * This describes what is spread by a kernel.
     */
    struct Density {
        /** The highest order of the multipoles (0 = charges, 1 = dipoles, 2 = quadrupoles). */
        int rank;
        /** The number of densities (1 or 2) that are spread at once. */
        int channels;
    };
    /**
     * This describes the window function, which must be symmetric.  It covers order grid points along each axis.  The value at
     * each of them is a polynomial of the position w of the atom between two grid points, which is in the range [0, 1).
     */
    struct Window {
        /** The number of grid points covered by the window function along each axis. */
        int order;
        /**
         * The first element contains the coefficients of the polynomials for all grid points, each of them from the highest to
         * the lowest power.  The following elements are the same for the derivatives of the window function.  There must be 1 or 3
         * of them.
         */
        std::vector<std::vector<float> > coefficients;
        /** The polynomials are functions of w-0.5 instead of w. */
        bool centered = false;
        /**
         * If this is more than 1, the range of w is divided into this many parts with a separate polynomial for each of
         * them.  The variable then goes from -0.5 to 0.5 within every part.
         */
        int subcells = 1;
    };
    /**
     * Get whether a grid can be divided into bricks.  This is not possible if the window function is too wide, or if the bricks
     * would need too much memory.
     *
     * @param order           the number of grid points covered by the window function along each axis
     * @param channels        the largest number of densities that are spread at once
     * @param gridSizeX       the size of the grid along x
     * @param gridSizeY       the size of the grid along y
     * @param gridSizeZ       the size of the grid along z
     */
    static bool supportsGrid(int order, int channels, int gridSizeX, int gridSizeY, int gridSizeZ);
    /**
     * Create a GridBricks.
     *
     * @param cc              the context for which to create it
     * @param numAtoms        the number of atoms
     * @param gridSizeX       the size of the grid along x
     * @param gridSizeY       the size of the grid along y
     * @param gridSizeZ       the size of the grid along z
     * @param window          the window function
     * @param densities       describes what is spread by each of the spreading kernels
     * @param slabMemory      if this is not 0 and storing all bricks would take more memory than this (in bytes), the grid is divided
     *                        into slabs if it has enough layers of bricks.  Only the bricks of about one slab are then stored at a
     *                        time, and the density can only be used by GridConvolution::spreadAndExecute().
     */
    GridBricks(ComputeContext& cc, int numAtoms, int gridSizeX, int gridSizeY, int gridSizeZ, const Window& window,
            const std::vector<Density>& densities, double slabMemory=0);
    /**
     * Get the defines needed for compiling gridBricks.cu.
     */
    std::map<std::string, std::string> getDefines() const;
    /**
     * Get source code that must be compiled before gridBricks.cu.  It contains the function that evaluates the window function
     * if that is possible with one polynomial per grid point.
     */
    const std::string& getWindowSource() const {
        return windowSource;
    }
    /**
     * Create the kernels for sorting atoms and for combining bricks to the full grid.
     *
     * @param program       the program that contains the kernels
     * @param posq          the positions of the atoms
     */
    void createKernels(ComputeProgram program, ArrayInterface& posq);
    /**
     * Add the arguments that describe the sorted atoms to a kernel: the first atom of every brick, the indices of the
     * atoms, and three arrays that describe their stencils.
     */
    void addAtomArgs(ComputeKernel& kernel);
    /**
     * Sort the atoms.  This must be called every time the positions change.
     */
    void sortAtoms(const mm_float4* periodicBoxVectors, const mm_float4* recipBoxVectors);
    /**
     * Execute a kernel that spreads atoms.  Its first argument must be the range of bricks to process, which is set by this
     * function.  This is only possible if there is a single slab.
     */
    void executeSpread(ComputeKernel& kernel);
    /**
     * Execute a kernel that spreads atoms, but only process the bricks of one slab.  The slabs must be processed in order, and
     * the density of each one must be used before the next one is processed.
     */
    void executeSpread(ComputeKernel& kernel, int slab);
    /**
     * Execute a kernel that interpolates from the grid.
     */
    void executeGather(ComputeKernel& kernel);
    /**
     * Combine the bricks to the full grid.
     */
    void sumBricks(ArrayInterface& grid, GridType type);
    /**
     * Get the array to which spreading kernels should write the density of each brick.
     */
    ArrayInterface& getBrickGrid() {
        return brickGrid;
    }
    /**
     * Get the number of bricks.
     */
    int getNumBricks() const {
        return numBricks[0]*numBricks[1]*numBricks[2];
    }
    /**
     * Get the number of bricks along one axis.
     */
    int getNumBricks(int axis) const {
        return numBricks[axis];
    }
    /**
     * Get the number of slabs into which the grid is divided.  Each of them consists of consecutive layers of bricks along x.
     */
    int getNumSlabs() const {
        return numSlabs;
    }
    /**
     * Get the grid points along x for which the density is complete once a slab has been processed.  The range can go past the
     * end of the grid, where it continues with the first points.
     */
    void getCompletedPlanes(int slab, int& firstPlane, int& numPlanes) const;
    /**
     * Get the number of grid points along one axis.
     */
    int getGridSize(int axis) const {
        return gridSize[axis];
    }
private:
    static const int GatherThreads = 256;
    static const int GatherCombineThreads = 64;
    static const int SumThreads = 128;
    /**
     * Get the largest number of grid points along each axis that a brick should have.
     */
    static double getMaxBrickSize(int order, int channels);
    /**
     * Get the size in bytes of a FloatVector in gridBricks.cu.
     */
    static int getVectorSize(int length);
    /**
     * Decide how to divide the grid into slabs.
     *
     * @param layerMemory   the size in bytes of a layer of padded bricks
     * @param slabMemory    how much memory the bricks used at the same time should take.  It can be more if the layers are large.
     */
    void selectSlabs(double layerMemory, double slabMemory);
    /**
     * Get the first layer of bricks of a slab.
     */
    int getSlabStart(int slab) const {
        return (slab*numBricks[0])/numSlabs;
    }
    /**
     * Get the index along x of the first grid point of a layer of bricks.
     */
    int getLayerStart(int layer) const {
        return (layer*gridSize[0]+numBricks[0]-1)/numBricks[0];
    }
    /**
     * Select the strides of a brick, and which rows of the stencil are processed at the same time.
     */
    void selectRows();
    /**
     * Approximate one derivative of the window function (0 for the function itself) at the points of the stencil by
     * polynomials of w-0.5, using that the window function is symmetric.
     *
     * @param polynomials   element i contains the coefficients for grid point i, from the lowest to the highest power.  The
     *                      ones for the second half of the points follow from the symmetry and are omitted.
     * @return the largest error, relative to the largest value
     */
    static double fitWindow(const Window& window, int derivative, std::vector<std::vector<double> >& polynomials);
    std::string createWindowSource() const;
    ComputeContext& cc;
    int numAtoms, gridSize[3], numBricks[3], overlap[3], brickSize[3], stride[2], order, spreadWarps, spreadAtoms, gatherMemory, offsetThreads, numSlabs, ringLayers;
    bool storeWindow;
    Window window;
    std::string windowSource;
    std::vector<std::vector<int> > rowSets;
    ComputeArray brickCount, brickOffset, atomBrick, atomOffset, brickAtoms, atomStencil, gridTheta, gridThetaHigh, brickGrid;
    std::vector<ComputeArray> windowCoefficients;
    ComputeKernel assignKernel, offsetKernel, sortKernel, sumKernel[3];
};

} // namespace OpenMM

#endif /*OPENMM_GRIDBRICKS_H_*/
