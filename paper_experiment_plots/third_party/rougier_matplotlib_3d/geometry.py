# Copyright (c) 2020 Nicolas P. Rougier. All rights reserved.
# Adapted from matplotlib-3d; BSD-2-Clause license in LICENSE.txt.
# Changes: retain only mesh/lighting/projection functions, use local NumPy helpers.
import numpy as np


def normalize(X):
    return X/(1e-16+np.sqrt((np.array(X)**2).sum(axis=-1)))[..., np.newaxis]

def transform(V, mvp, viewport=None):
    """
    Apply transform mvp to vertices V

    Parameters
    ----------
    V : (n,3) array
      Vertices array

    mvp: 4x4 array
      Transform matrix

    viewport: 4x4 array
      Viewport matrix (default is None)

    Returns
    -------
    (n,3) array of transformed vertices
    """
    
    V = np.asarray(V) 
    shape = V.shape
    V = V.reshape(-1,3)
    ones = np.ones(len(V), dtype=float)
    V = np.c_[V.astype(float), ones]      # Homogenous coordinates
    V = V @ mvp.T                         # Transformed coordinates
    if viewport is not None:
        V = V @ viewport.T
    V = V/V[:,3].reshape(-1,1)            # Normalization
    V = V[:,:3]                           # Normalized device coordinates
    return V.reshape(shape)

def sphere(radius=1.0, slices=32, stacks=32):
    slices += 1
    stacks += 1
    n = slices*stacks
    vertices = np.zeros((n,3))
    theta1 = np.repeat(np.linspace(0,     np.pi, stacks, endpoint=True), slices)
    theta2 = np.tile  (np.linspace(0, 2 * np.pi, slices, endpoint=True), stacks)

    vertices[:,1] = np.sin(theta1) * np.cos(theta2) * radius
    vertices[:,2] =                  np.cos(theta1) * radius
    vertices[:,0] = np.sin(theta1) * np.sin(theta2) * radius

    indices = []
    for i in range(stacks-1):
        for j in range(slices-1):
            indices.append(i*(slices) + j        )
            indices.append(i*(slices) + j+1      )
            indices.append(i*(slices) + j+slices+1)

            indices.append(i*(slices) + j+slices+1)
            indices.append(i*(slices) + j+slices  )
            indices.append(i*(slices) + j        )

    indices = np.array(indices)
    indices = indices.reshape(len(indices)//3,3)
    return vertices, indices

def lighting(F, direction =  (1,1,1),
             ambient_color = (1,0,0), ambient_strength = 0.2,
             diffuse_color = (1,1,1), diffuse_strength = 0.8,
             specular_color = (1,1,1), shininess = 0):

    # Faces center
    C = F.mean(axis=1)
    
    # Faces normal
    N = normalize(np.cross(F[:,2]-F[:,0], F[:,1]-F[:,0]))
    
    # Relative light direction
    D = normalize(C - direction)
    
    # Diffuse term
    diffuse = np.clip((N*D).sum(-1).reshape(-1,1), 0, 1)

    # Specular term
    specular = 0
    if shininess: specular = np.power(diffuse, shininess)
    
    return np.minimum(1, (ambient_color*ambient_strength +
                          diffuse*diffuse_color*diffuse_strength +
                          specular*specular_color))
