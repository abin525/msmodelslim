# Contributing to Mindstudio ModelSlim

Thank you for considering contributing to MindStudio ModelSlim! We welcome contributions in any form—whether it's fixing bugs, enhancing features, improving documentation, or providing feedback and suggestions. Whether you're an experienced developer or participating in an open source project for the first time, your help is invaluable.

Your support can take many forms:

- Reporting issues or unexpected behavior.
- Suggesting or implementing new features.
- Improving or expanding documentation.
- Reviewing pull requests and assisting other contributors.
- Sharing recommendations: Introducing MindStudio ModelSlim in blog posts or social media, or giving a 🌟 to the repository project.

We look forward to your participation!

# Finding Issues to Contribute To

Looking for a starting point for new issues? You can check out the following issues:

- [good-first-issue](https://gitcode.com/Ascend/msmodelslim/issues?categorysearch=%255B%257B%22field%22:%22order_by_sort%22,%22value%22:%22created_at_desc%22,%22label%22:%22%E6%9C%80%E8%BF%91%E5%88%9B%E5%BB%BA%22%257D,%257B%22field%22:%22labels%22,%22value%22:%255B%257B%22id%22:22797,%22name%22:%22good-first-issue%22%257D%255D,%22label%22:%22good-first-issue%22%257D%255D&state=all&order_by=created_at&sort=desc&scope=all&page=1)
- [help-wanted](https://gitcode.com/Ascend/msmodelslim/issues?categorysearch=%255B%257B%22field%22:%22order_by_sort%22,%22value%22:%22created_at_desc%22,%22label%22:%22%E6%9C%80%E8%BF%91%E5%88%9B%E5%BB%BA%22%257D,%257B%22field%22:%22labels%22,%22value%22:%255B%257B%22id%22:22796,%22name%22:%22help-wanted%22%257D%255D,%22label%22:%22help-wanted%22%257D%255D&state=all&order_by=created_at&sort=desc&scope=all&page=1)
- In addition to the two beginner-friendly issues mentioned above, we also provide other [issue templates](https://gitcode.com/Ascend/msmodelslim/tree/master/.gitcode/ISSUE_TEMPLATE) for reference.
- In addition, you can also learn about the development plan and planning through [RFC](https://gitcode.com/Ascend/msmodelslim/issues?categorysearch=%255B%257B%22field%22:%22order_by_sort%22,%22value%22:%22created_at_desc%22,%22label%22:%22%E6%9C%80%E8%BF%91%E5%88%9B%E5%BB%BA%22%257D,%257B%22field%22:%22labels%22,%22value%22:%255B%257B%22id%22:25328,%22name%22:%22rfc%22%257D%255D,%22label%22:%22rfc%22%257D%255D&state=all&order_by=created_at&sort=desc&scope=all&page=1) and [Roadmap](https://gitcode.com/Ascend/msmodelslim/issues?categorysearch=%255B%257B%22field%22:%22labels%22,%22value%22:%255B%257B%22id%22:22807,%22name%22:%22roadmap%22%257D%255D,%22label%22:%22roadmap%22%257D,%257B%22field%22:%22order_by_sort%22,%22value%22:%22created_at_desc%22,%22label%22:%22%E6%8E%92%E5%BA%8F%22%257D%255D&state=all&order_by=created_at&sort=desc&scope=all&page=1).

# Pull Requests and Code Reviews

Thanks for submitting your PR! To optimize the review process, please follow these guidelines:

Follow our Pull Request [template and specifications](https://gitcode.com/Ascend/msmodelslim/blob/master/.gitcode/PULL_REQUEST_TEMPLATE.md).

For details, see the developer documentation [Model Access Guide](https://msmodelslim.readthedocs.io/zh-cn/latest/zh/developer_guide/integrating_models/).

For changes involving user-end functions, update the corresponding user and developer documents.

Add or update tests in the CI workflow. If no test is required, provide the reason.
  
After the preceding preparations are complete, run the compile command to trigger the robot to compile the pipeline.

After the pipeline is successfully compiled, contact the [repository management and maintenance members](https://gitcode.com/Ascend/msmodelslim/member) to review and merge the code.

A pull request can be merged only after the following four labels are added in sequence:

   1. ascend-cla/yes: CLA check. You need to sign the CLA for the first time. After the CLA is signed, this label is automatically obtained each time you submit the code.
   2. ci-pipeline-passed: CI pipeline, which is triggered by commenting `compile` in the pull request process. If the CI pipeline check fails, you need to modify the code as prompted and submit it again.
   3. lgtm: This label is provided by reviewers. After the reviewers approve the code, they will comment `/lgtm` in the pull request process to trigger the lgtm label.
   4. approved: This label is provided by committers. After the committers approve the code, they will comment `/approved` in the pull request process to trigger the approved label.

   When your pull request has all the four labels, it will be merged into the main branch.

## Best Practices of Pull Requests

- Keep the PR size moderate for easy review.
- A PR should address only one issue or implement only one function.
- Respond to review comments in a timely manner.
- Keep the PR synchronized with the main branch and resolve conflicts in a timely manner.

# Building and Testing

After a PR is submitted, comment compile to trigger the PR-pipeline. The platform will automatically perform compilation, build, code check, and developer test. If there are any errors, please fix them according to the error messages. If you have any questions, please contact the [repository management and maintenance members](https://gitcode.com/Ascend/msmodelslim/member).

## PR Types

Only PRs of specific types can be reviewed. Add a proper prefix before your PR title to specify the PR type. Use one of the following classifications:

- `[Feature]`: code related to new features.
- `[Bugfix]`: bug code related to bug fixes.
- `[Doc]`: code related to documentation.
- `[Test]`: code related to developer tests.

## Commit Requirement

To keep the commit history clear, ensure that each PR contains only one commit.
If your PR currently contains multiple commits, use any of the following methods (including but not limited to) to combine them into a single commit before submitting. (Although GitCode provides the `squash merge` option when merging PRs, it is still considered a best practice to consolidate the PR into a single, concise commit in advance, which is also favored by committers.)

### Method 1: (Recommended) Interactive Rebasing

- View the latest commits to be combined (e.g., the last three commits):

``` bash
git log --oneline -n 3
```

- Start interactive rebase (replace `N` with the number of commits to be combined):

``` bash
git rebase -i HEAD~N
```

- In the opened editor:
    - Keep the `pick` of the first commit.
    - Change the `pick` before the other commits to `squash` (or `s` for short).
- Save and close the editor. A new window will open for you to write a concise and meaningful commit message for the combined commit.
- Force push the updated branch (only for your own feature branch):

``` bash
git push --force-with-lease origin your-branch-name
```

### Method 2: Reset + New Commit

```bash
# Obtain the latest target branch (for example, master) to be merged.
git fetch origin master

# Soft-reset to the main branch. This operation saves all modifications and goes back to the staging area.
git reset --soft origin/master

# Commit all changes as a new commit.
git commit -m "feat: concise description of your change"

# Forcibly push the commit to update the PR branch.
git push --force-with-lease origin your-branch-name

```

> Note: If you are not sure which target branch you should base on, check the default branch of the repository or consult the maintainer.
<br/>
> Warning: Do not force push to shared or protected branches.

# Acknowledgment

We appreciate your contributions to MindStudio ModelSlim. Every effort you make makes this project more powerful and easier to use. Have fun creating and coding!
