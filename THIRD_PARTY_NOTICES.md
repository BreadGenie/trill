# Third-Party Notices

This repository distributes runtime weights derived from the following third-party work.

## DeepFilterNet3

- Source: <https://github.com/Rikorose/DeepFilterNet>
- Authors: Hendrik Schröter, Alberto N. Escalante-B., Tobias Rosenkranz, Andreas Maier (and contributors)
- License: Dual-licensed under MIT License and Apache License, Version 2.0
- Artifact used: DeepFilterNet3 pretrained backbone (`model_120.ckpt.best`)

The shipped `assets/trill_v5.sflt` weight file contains a fine-tuned DeepFilterNet3 backbone paired with Trill's `LearnedCorrectionNet` residual head, exported in the `SFLT` v5 mixed INT8/FP16 (`keep_df`) format.

### MIT License (DeepFilterNet)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### Apache License, Version 2.0 (DeepFilterNet)

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>.

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.
